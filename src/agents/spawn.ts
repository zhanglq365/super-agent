import type { ModelMessage } from 'ai';
import type { ToolScope } from '../tools/registry.js';
import type { SubAgentRegistry } from './registry.js';
import type { SpawnRequest } from './types.js';
import type { UsageTracker } from '../usage/tracker.js';
import type { LocalTraceRecorder } from '../trace/recorder.js';
import { agentLoop } from '../agent/loop.js';

export interface SystemPromptBuildContext {
  scope: ToolScope;
  sessionId?: string;
  messageCount: number;
}

export interface SpawnContext {
  model: any;
  registry: ToolScope;
  agentRegistry: SubAgentRegistry;
  buildSystem: (ctx?: SystemPromptBuildContext) => string;
  currentDepth: number;
  tracker?: UsageTracker;
  trace?: LocalTraceRecorder;
  parentSpanId?: string;
  signal?: AbortSignal;
  sessionId?: string;
  silent?: boolean;
}

const SUB_AGENT_MAX_STEPS = 10;
const LEAF_EXCLUDED_TOOLS = new Set(['spawn_agent']);

const AGENT_COLORS = [
  '\x1b[36m',  // cyan
  '\x1b[33m',  // yellow
  '\x1b[35m',  // magenta
  '\x1b[32m',  // green
  '\x1b[34m',  // blue
];
const RESET = '\x1b[0m';

function agentTag(index: number, runId: string): string {
  const color = AGENT_COLORS[index % AGENT_COLORS.length];
  return `${color}[Agent-${index + 1}:${runId}]${RESET}`;
}

function extractLastAssistantText(messages: ModelMessage[]): string | null {
  const lastAssistant = [...messages].reverse().find(m => m.role === 'assistant');
  if (!lastAssistant) return null;
  if (typeof lastAssistant.content === 'string') {
    return lastAssistant.content || null;
  }
  if (Array.isArray(lastAssistant.content)) {
    const text = lastAssistant.content
      .filter((p: any) => p.type === 'text')
      .map((p: any) => p.text)
      .join('');
    return text || null;
  }
  return null;
}

export async function spawnAgent(
  request: SpawnRequest,
  ctx: SpawnContext,
  index = 0,
): Promise<string> {
  const { ok, reason } = ctx.agentRegistry.canSpawn(ctx.currentDepth);
  if (!ok) return `[spawn] 拒绝: ${reason}`;

  const runId = ctx.agentRegistry.generateId();
  const tag = agentTag(index, runId);
  const nextDepth = ctx.currentDepth + 1;
  const maxSpawnDepth = ctx.agentRegistry.getConfig().maxSpawnDepth;

  ctx.agentRegistry.register({
    id: runId,
    task: request.task,
    status: 'running',
    depth: nextDepth,
    startedAt: new Date().toISOString(),
  });

  // 为子 Agent 派生独立的 SessionToolScope：
  // 1. 继承父会话的角色与已发现工具（防止权限逃逸）
  // 2. 拥有独立的读写并发锁（彻底消除与父级 spawn_agent 排他锁的重入死锁）
  // 3. 达到最大嵌套深度时自动屏蔽 spawn_agent 工具
  const childScope = ctx.registry.createChildScope({
    sessionId: ctx.sessionId ? `${ctx.sessionId}:${runId}` : runId,
    depth: nextDepth,
    excludeTools: nextDepth >= maxSpawnDepth ? LEAF_EXCLUDED_TOOLS : undefined,
    allowTools: request.tools ? new Set(request.tools) : undefined,
  });

  const timeout = request.timeout || ctx.agentRegistry.getConfig().defaultTimeout;
  const timeoutAc = new AbortController();
  const timer = setTimeout(() => timeoutAc.abort(), timeout);
  const combinedSignal = ctx.signal
    ? AbortSignal.any([ctx.signal, timeoutAc.signal])
    : timeoutAc.signal;

  if (!ctx.silent) {
    console.log(`  ${tag} 启动: ${request.task.slice(0, 50)}`);
  }

  const messages: ModelMessage[] = [{ role: 'user', content: request.task }];

  const subSpan = ctx.trace
    ? await ctx.trace.startSpan({
        name: `subagent:${runId}`,
        kind: 'subagent',
        parentSpanId: ctx.parentSpanId,
        attributes: { task: request.task.slice(0, 120), depth: nextDepth },
      })
    : undefined;

  try {
    const baseSystem = ctx.buildSystem({
      scope: childScope,
      sessionId: childScope.getSessionId(),
      messageCount: messages.length,
    });
    const system =
      baseSystem +
      '\n\n[子 Agent 模式] 你是一个被派出去执行具体任务的子 Agent。直接完成任务并输出结论，保持简洁。' +
      '\n当你需要同时获取多个独立信息时（比如读多个文件、搜多个关键词），尽可能在一次回复中并行调用多个工具，不要一个个串行调。';

    await agentLoop(ctx.model, childScope, messages, system, {
      tracker: ctx.tracker,
      trace: ctx.trace,
      parentSpanId: subSpan?.spanId ?? ctx.parentSpanId,
      tag,
      maxSteps: SUB_AGENT_MAX_STEPS,
      signal: combinedSignal,
      sessionId: childScope.getSessionId(),
      silent: ctx.silent,
      summarizeOnMaxSteps: true,
    });

    if (combinedSignal.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }

    const result = extractLastAssistantText(messages) ?? '(无输出)';
    ctx.agentRegistry.complete(runId, result);
    await subSpan?.end({ status: 'completed', attributes: { resultChars: result.length } });
    if (!ctx.silent) {
      console.log(`  ${tag} 完成 ✓ (${result.length} 字符)`);
    }
    return result;
  } catch (err: any) {
    const isParentCancel = Boolean(ctx.signal?.aborted);
    const isTimeout = !isParentCancel && timeoutAc.signal.aborted;
    const isAbort = isParentCancel || isTimeout || err?.name === 'AbortError';
    const errorMsg = isParentCancel
      ? '父任务已取消'
      : isTimeout
        ? `执行超时 (${timeout / 1000}s)`
        : (err?.message || String(err));

    ctx.agentRegistry.fail(runId, errorMsg);
    await subSpan?.end({
      status: isAbort ? 'cancelled' : 'failed',
      error: errorMsg,
    });
    if (!ctx.silent) {
      console.log(`  ${tag} ${isTimeout ? '超时' : isParentCancel ? '已取消' : '失败'} ✗: ${errorMsg}`);
    }

    if (isAbort) {
      const partialText = extractLastAssistantText(messages);
      if (partialText) return `[部分结果] ${partialText}`;
    }
    return `[sub-agent 执行失败] ${errorMsg}`;
  } finally {
    clearTimeout(timer);
  }
}

export async function spawnParallel(
  requests: SpawnRequest[],
  ctx: SpawnContext,
): Promise<Array<{ task: string; result: string }>> {
  const maxConcurrent = ctx.agentRegistry.getConfig().maxConcurrent;
  const activeCount = ctx.agentRegistry.getActiveRuns().length;
  const available = maxConcurrent - activeCount;
  if (available <= 0) {
    return requests.map(r => ({ task: r.task, result: `[spawn] 拒绝: 已达最大并发数 ${maxConcurrent}` }));
  }
  const toRun = requests.slice(0, available);
  const rejected = requests.slice(available);
  if (rejected.length > 0 && !ctx.silent) {
    console.log(`  ⚠ 请求 ${requests.length} 个子 Agent，但最大并发为 ${maxConcurrent}，只执行前 ${toRun.length} 个`);
  }
  if (!ctx.silent) {
    console.log(`\n  ┌─ 派发 ${toRun.length} 个子 Agent 并行执行 ─┐`);
  }
  const results = await Promise.all(
    toRun.map(async (req, i) => {
      const result = await spawnAgent(req, ctx, i);
      return { task: req.task, result };
    }),
  );
  for (const r of rejected) {
    results.push({ task: r.task, result: `[spawn] 拒绝: 超出最大并发数 ${maxConcurrent}，本次未执行` });
  }
  if (!ctx.silent) {
    console.log(`  └─ 全部完成 (${results.length}/${requests.length}) ─┘\n`);
  }
  return results;
}
