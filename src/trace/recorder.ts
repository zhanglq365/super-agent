import { appendFile, mkdir, readdir, readFile, stat, unlink } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import type { ModelMessage } from 'ai';
import type { StepUsage } from '../usage/tracker.js';

export type TraceStatus = 'completed' | 'failed' | 'cancelled';

/**
 * 遵循 OpenTelemetry GenAI 语义规范思想的 Span 类型分类：
 * - agent: 顶层 Agent Run 根 Span
 * - llm: 单步模型推理调用
 * - tool: 单个工具执行耗时与状态
 * - subagent: 嵌套派发的子 Agent 执行树
 * - compaction: 上下文压缩/摘要操作
 * - approval: HITL 人工审批挂起耗时
 */
export type SpanKind = 'agent' | 'llm' | 'tool' | 'subagent' | 'compaction' | 'approval';

export interface TraceOptions {
  directory?: string;
  sessionId: string;
  model: string;
  channel?: string;
}

export interface StartSpanInput {
  name: string;
  kind: SpanKind;
  parentSpanId?: string;
  attributes?: Record<string, unknown>;
}

export interface EndSpanInput {
  status?: TraceStatus;
  attributes?: Record<string, unknown>;
  error?: unknown;
}

export interface TraceSpanHandle {
  readonly spanId: string;
  readonly parentSpanId?: string;
  end(input?: EndSpanInput): Promise<void>;
}

interface StepStartedInput {
  step: number;
  system: string;
  messages: ModelMessage[];
  parentSpanId?: string;
}

interface StepCompletedInput {
  step: number;
  text: string;
  outputMessages: ModelMessage[];
  usage: StepUsage;
  parentSpanId?: string;
}

const SECRET_KEY = /api[-_]?key|token|secret|password|authorization/i;

function sanitize(value: unknown, key = ''): unknown {
  if (SECRET_KEY.test(key)) return '[REDACTED]';
  if (Array.isArray(value)) return value.map(item => sanitize(item));
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .map(([childKey, childValue]) => [childKey, sanitize(childValue, childKey)]),
    );
  }
  return value;
}

function safeName(value: string): string {
  return value.replace(/[^a-zA-Z0-9_-]/g, '-').slice(0, 80) || 'default';
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * 本地 JSONL 链路追踪器（支持父子 Span 树）：
 * 将每次请求建模为一棵树：Root(AgentRun) → LLM Step / ToolExecution / SubAgentRun，
 * 并通过单调递增的 spanId 关联跨异步并发与嵌套子 Agent 的完整调用路径。
 */
export class LocalTraceRecorder {
  readonly traceId: string;
  readonly rootSpanId: string;
  readonly filePath: string;
  private readonly startedAt = Date.now();
  private readonly stepStartedAt = new Map<number, number>();
  private spanSeq = 0;
  private writeFailed = false;

  private constructor(readonly options: TraceOptions) {
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    this.traceId = `${safeName(options.sessionId)}-${stamp}-${Math.random().toString(36).slice(2, 6)}`;
    this.rootSpanId = 'span-0';
    this.filePath = join(options.directory ?? '.traces', `${this.traceId}.jsonl`);
  }

  static async start(options: TraceOptions): Promise<LocalTraceRecorder> {
    const recorder = new LocalTraceRecorder(options);
    await mkdir(dirname(recorder.filePath), { recursive: true });
    await recorder.write({
      type: 'trace_started',
      traceId: recorder.traceId,
      rootSpanId: recorder.rootSpanId,
      sessionId: options.sessionId,
      model: options.model,
      channel: options.channel,
      timestamp: new Date().toISOString(),
    });
    return recorder;
  }

  /**
   * 开启一个层级化 Span，返回句柄用于在操作结束时写入精确耗时与状态。
   */
  async startSpan(input: StartSpanInput): Promise<TraceSpanHandle> {
    const spanId = `span-${++this.spanSeq}`;
    const parentSpanId = input.parentSpanId ?? this.rootSpanId;
    const startMs = Date.now();

    await this.write({
      type: 'span_started',
      traceId: this.traceId,
      spanId,
      parentSpanId,
      kind: input.kind,
      name: input.name,
      timestamp: new Date(startMs).toISOString(),
      ...(input.attributes ? { attributes: sanitize(input.attributes) } : {}),
    });

    let ended = false;
    return {
      spanId,
      parentSpanId,
      end: async (endInput: EndSpanInput = {}) => {
        if (ended) return;
        ended = true;
        await this.write({
          type: 'span_finished',
          traceId: this.traceId,
          spanId,
          parentSpanId,
          kind: input.kind,
          name: input.name,
          status: endInput.status ?? (endInput.error ? 'failed' : 'completed'),
          durationMs: Date.now() - startMs,
          timestamp: new Date().toISOString(),
          ...(endInput.attributes ? { attributes: sanitize(endInput.attributes) } : {}),
          ...(endInput.error !== undefined ? { error: errorMessage(endInput.error) } : {}),
        });
      },
    };
  }

  async recordStepStarted(input: StepStartedInput): Promise<void> {
    this.stepStartedAt.set(input.step, Date.now());
    await this.write({
      type: 'step_started',
      traceId: this.traceId,
      parentSpanId: input.parentSpanId ?? this.rootSpanId,
      timestamp: new Date().toISOString(),
      step: input.step,
      context: sanitize({ system: input.system, messages: input.messages }),
    });
  }

  async recordAttemptError(step: number, attempt: number, error: unknown): Promise<void> {
    await this.write({
      type: 'step_attempt_failed',
      traceId: this.traceId,
      timestamp: new Date().toISOString(),
      step,
      attempt,
      error: errorMessage(error),
    });
  }

  async recordStepCompleted(input: StepCompletedInput): Promise<void> {
    const startedAt = this.stepStartedAt.get(input.step) ?? Date.now();
    await this.write({
      type: 'step_completed',
      traceId: this.traceId,
      parentSpanId: input.parentSpanId ?? this.rootSpanId,
      timestamp: new Date().toISOString(),
      step: input.step,
      durationMs: Date.now() - startedAt,
      output: sanitize({ text: input.text, messages: input.outputMessages }),
      usage: input.usage,
    });
  }

  async finish(status: TraceStatus, error?: unknown): Promise<void> {
    await this.write({
      type: 'trace_finished',
      traceId: this.traceId,
      rootSpanId: this.rootSpanId,
      timestamp: new Date().toISOString(),
      status,
      durationMs: Date.now() - this.startedAt,
      ...(error === undefined ? {} : { error: errorMessage(error) }),
    });
  }

  private async write(event: Record<string, unknown>): Promise<void> {
    if (this.writeFailed) return;
    try {
      await appendFile(this.filePath, JSON.stringify(event) + '\n', 'utf8');
    } catch (error) {
      this.writeFailed = true;
      console.warn(`  [Trace] 写入失败，已停止记录: ${errorMessage(error)}`);
    }
  }
}

interface SpanNode {
  spanId: string;
  parentSpanId: string;
  kind: string;
  name: string;
  status: string;
  durationMs?: number;
  children: SpanNode[];
}

/**
 * 解析并渲染 Trace 文件：
 * - 展示原有 Step 摘要（耗时、Token、工具调用）；
 * - 若包含层级 Span 记录，则按父子关系渲染树状耗时瀑布图，方便定位慢工具与子 Agent 瓶颈。
 */
export async function inspectTrace(filePath: string): Promise<string> {
  const content = await readFile(filePath, 'utf8');
  const events = content.trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
  const started = events.find(event => event.type === 'trace_started');
  const finished = [...events].reverse().find(event => event.type === 'trace_finished');
  const rootSpanId = started?.rootSpanId ?? 'span-0';

  const lines = [
    `Trace ${started?.traceId ?? filePath}` +
      (finished?.durationMs !== undefined ? ` (${finished.durationMs}ms)` : ''),
  ];

  // 1. Step 摘要
  let totalTokens = 0;
  for (const event of events) {
    if (event.type === 'step_started') {
      lines.push(`  Step ${event.step}: context ${event.context.messages.length} messages`);
    }
    if (event.type === 'step_completed') {
      const stepTokens =
        (event.usage?.inputTokens ?? 0) +
        (event.usage?.outputTokens ?? 0) +
        (event.usage?.cacheReadTokens ?? 0) +
        (event.usage?.cacheWriteTokens ?? 0);
      totalTokens += stepTokens;
      const toolCalls = event.output.messages
        .flatMap((message: any) => Array.isArray(message.content) ? message.content : [])
        .filter((part: any) => part.type === 'tool-call')
        .map((part: any) => part.toolName);
      const tools = toolCalls.length > 0 ? ` · tools: ${toolCalls.join(', ')}` : '';
      lines.push(`    completed in ${event.durationMs}ms · ${stepTokens} tokens${tools}`);
    }
  }

  // 2. 层级 Span 瀑布树
  const spanMap = new Map<string, SpanNode>();
  const spanOrder: SpanNode[] = [];
  for (const event of events) {
    if (event.type === 'span_started') {
      const node: SpanNode = {
        spanId: event.spanId,
        parentSpanId: event.parentSpanId ?? rootSpanId,
        kind: event.kind,
        name: event.name,
        status: 'running',
        children: [],
      };
      spanMap.set(node.spanId, node);
      spanOrder.push(node);
    } else if (event.type === 'span_finished') {
      const node = spanMap.get(event.spanId);
      if (node) {
        node.status = event.status ?? 'completed';
        node.durationMs = event.durationMs;
      }
    }
  }

  if (spanOrder.length > 0) {
    const roots: SpanNode[] = [];
    for (const node of spanOrder) {
      const parent = spanMap.get(node.parentSpanId);
      if (parent && parent !== node) {
        parent.children.push(node);
      } else {
        roots.push(node);
      }
    }

    lines.push('  Span Tree:');
    const renderNode = (node: SpanNode, depth: number) => {
      const indent = '    ' + '  '.repeat(depth);
      const dur = node.durationMs !== undefined ? `${node.durationMs}ms` : 'running';
      lines.push(`${indent}└─ [${node.kind}] ${node.name} (${dur}, ${node.status})`);
      for (const child of node.children) {
        renderNode(child, depth + 1);
      }
    };
    for (const root of roots) {
      renderNode(root, 0);
    }
  }

  lines.push(`  Status: ${finished?.status ?? 'incomplete'} · Total Tokens: ${totalTokens}`);
  return lines.join('\n');
}

/**
 * 按保留天数清理过期 Trace 文件，防止长期运行的生产容器被 `.traces/` 撑满磁盘。
 */
export async function pruneOldTraces(
  directory: string = '.traces',
  maxAgeDays: number = 14,
  nowMs: number = Date.now(),
): Promise<number> {
  const cutoff = nowMs - Math.max(1, maxAgeDays) * 24 * 60 * 60 * 1000;
  let files: string[];
  try {
    files = await readdir(directory);
  } catch {
    return 0;
  }

  let removed = 0;
  for (const file of files) {
    if (!file.endsWith('.jsonl')) continue;
    const full = join(directory, file);
    try {
      const info = await stat(full);
      if (info.mtimeMs < cutoff) {
        await unlink(full);
        removed++;
      }
    } catch {
      // 忽略并发删除或权限异常
    }
  }
  return removed;
}

/**
 * 清理过期的临时落盘文件（如 `.tmp/bash-*.log`），避免常驻容器磁盘被大输出撑爆。
 */
export async function pruneTempSpillFiles(
  directory: string = '.tmp',
  maxAgeDays: number = 3,
  nowMs: number = Date.now(),
): Promise<number> {
  const cutoff = nowMs - Math.max(1, maxAgeDays) * 24 * 60 * 60 * 1000;
  let files: string[];
  try {
    files = await readdir(directory);
  } catch {
    return 0;
  }

  let removed = 0;
  for (const file of files) {
    if (!file.startsWith('bash-') || !file.endsWith('.log')) continue;
    const full = join(directory, file);
    try {
      const info = await stat(full);
      if (info.mtimeMs < cutoff) {
        await unlink(full);
        removed++;
      }
    } catch {
      // 忽略并发删除或权限异常
    }
  }
  return removed;
}
