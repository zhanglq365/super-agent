import { createHash, timingSafeEqual } from 'node:crypto';
import { Hono } from 'hono';
import { bodyLimit } from 'hono/body-limit';
import { cors } from 'hono/cors';
import { streamSSE } from 'hono/streaming';
import { serve, type ServerType } from '@hono/node-server';
import type { ToolRegistry } from '../tools/registry.js';
import type { SystemPromptBuildContext } from '../agents/spawn.js';
import type { Role } from '../security/roles.js';
import type { ApprovalDecision, ApprovalResponse } from '../security/approval.js';
import type { UsageTracker } from '../usage/tracker.js';
import { SessionManager } from '../session/manager.js';
import { logger } from '../observability/logger.js';
import type { FinOpsGuard } from '../security/guardrails.js';
import { createTurnRunner, type TurnRunner } from '../runtime/turn-runner.js';

export interface ReadyCheckResult {
  ready: boolean;
  checks: Record<string, { ok: boolean; detail?: string }>;
}

export interface AgentApiServerOptions {
  model: any;
  /** 可选备用降级模型（主模型故障或触发 FinOps 软配额时自动切换） */
  fallbackModel?: any;
  /** 可选摘要专用低成本模型 */
  summaryModel?: any;
  registry: ToolRegistry;
  buildSystem: (ctx?: SystemPromptBuildContext) => string;
  sessionManager?: SessionManager;
  /** 可选统一 TurnRunner（未传时内部基于上述依赖自动构建） */
  turnRunner?: TurnRunner;
  tracker?: UsageTracker;
  /** 可选 AI FinOps 限流与日度成本配额守卫 */
  finOpsGuard?: FinOpsGuard;
  /** 单次最大输入字符数（默认 32000） */
  maxInputChars?: number;
  /** 是否对 SSE 出站文本做敏感凭据脱敏（默认 true） */
  redactOutput?: boolean;
  /** 可选 Bearer API Key；配置后所有 /api/v1/* 请求必须携带 Authorization: Bearer <apiKey> */
  apiKey?: string;
  /** 是否强制要求配置 apiKey（生产模式默认 true；未配置时启动直接 Fail-Fast 抛错） */
  requireAuth?: boolean;
  /** 允许的 CORS Origin 白名单（默认空，不输出跨域放行头） */
  corsOrigins?: string[];
  /** 请求体最大字节数限制（默认 256KB） */
  maxBodyBytes?: number;
  /** Trace 输出目录（默认 .traces） */
  traceDir?: string;
  /** 默认会话存储基目录 */
  baseDir?: string;
  /** 是否持久化会话（默认 true） */
  persistSessions?: boolean;
  /** 默认角色 */
  defaultRole?: Role;
  /** HITL 审批超时毫秒数（默认 60000） */
  approvalTimeoutMs?: number;
  /** 自定义就绪探针检查（如检查 SQLite、MCP 与模型配置） */
  checkReady?: () => ReadyCheckResult | Promise<ReadyCheckResult>;
}

interface PendingApproval {
  approvalId: string;
  toolName: string;
  resolve: (res: ApprovalResponse) => void;
}

interface ActiveRun {
  runId: string;
  sessionId: string;
  abortController: AbortController;
  pendingApproval?: PendingApproval;
}

export interface AgentApiRuntime {
  app: Hono;
  sessionManager: SessionManager;
  getActiveRunCount(): number;
  /** 标记服务进入排水停机态：/readyz 立即返回 503，拒绝新 Run 请求 */
  setDraining(draining: boolean): void;
  /**
   * 优雅停机排水（Graceful Drain）：
   * 先停止接新流量，等待所有在途 Run 自然完成；若超出 timeoutMs 宽限期则强制取消剩余任务。
   */
  drain(timeoutMs?: number): Promise<{ drainedCleanly: boolean; remaining: number }>;
  cancelAllRuns(): void;
  listen(port: number, host?: string): ServerType;
}

function generateId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

/** 使用 SHA-256 + timingSafeEqual 做常量时间 Bearer Token 比对，防止时序侧信道攻击 */
function verifyBearerToken(authHeader: string, expectedKey: string): boolean {
  if (!authHeader.startsWith('Bearer ')) return false;
  const provided = authHeader.slice(7);
  const actualDigest = createHash('sha256').update(provided).digest();
  const expectedDigest = createHash('sha256').update(expectedKey).digest();
  return timingSafeEqual(actualDigest, expectedDigest);
}

/**
 * 构建生产级 Agent HTTP + SSE 服务网关（薄 Adapter，核心执行委托给 TurnRunner）：
 * - GET  /healthz                       存活探针
 * - GET  /readyz                        就绪探针
 * - POST /api/v1/sessions/:id/runs      SSE 流式执行接口（输出结构化事件流）
 * - POST /api/v1/runs/:runId/cancel     实时中断在途推理与子进程
 * - POST /api/v1/runs/:runId/approve    提交 HITL 人工审批决策并唤醒挂起任务
 */
export function createAgentApiServer(options: AgentApiServerOptions): AgentApiRuntime {
  const requireAuth = options.requireAuth ?? process.env.NODE_ENV === 'production';
  const apiKey = options.apiKey?.trim() || undefined;
  if (requireAuth && !apiKey) {
    throw new Error(
      'Refusing to start HTTP API server without SUPER_AGENT_API_KEY when requireAuth/production mode is enabled',
    );
  }

  const startedAt = Date.now();
  const app = new Hono();
  const activeRuns = new Map<string, ActiveRun>();
  const runCounters = {
    completed: 0,
    failed: 0,
    cancelled: 0,
    rejected: 0,
    rate_limited: 0,
  };
  let isDraining = false;
  const drainWaiters: Array<() => void> = [];

  const notifyDrainIfIdle = () => {
    if (activeRuns.size === 0 && drainWaiters.length > 0) {
      for (const resolve of drainWaiters.splice(0)) resolve();
    }
  };

  const sessionManager =
    options.turnRunner?.sessionManager ??
    options.sessionManager ??
    new SessionManager({
      registry: options.registry,
      baseDir: options.baseDir ?? '.',
      defaultRole: options.defaultRole,
      persist: options.persistSessions ?? true,
    });

  const turnRunner =
    options.turnRunner ??
    createTurnRunner({
      model: options.model,
      fallbackModel: options.fallbackModel,
      summaryModel: options.summaryModel,
      registry: options.registry,
      sessionManager,
      buildSystem: options.buildSystem,
      tracker: options.tracker,
      finOpsGuard: options.finOpsGuard,
      maxInputChars: options.maxInputChars,
      redactOutput: options.redactOutput,
      traceDir: options.traceDir,
      enableTrace: true,
      defaultApprovalTimeoutMs: options.approvalTimeoutMs,
    });

  // ── 1. 健康与就绪探针（免认证，供 K8s / Docker / 负载均衡探测） ─────────

  app.get('/healthz', (c) => {
    return c.json({
      status: 'ok',
      uptimeMs: Date.now() - startedAt,
      activeRuns: activeRuns.size,
    });
  });

  app.get('/readyz', async (c) => {
    if (isDraining) {
      return c.json(
        {
          status: 'draining',
          activeRuns: activeRuns.size,
          checks: { shutdown: { ok: false, detail: 'server is draining for shutdown' } },
        },
        503,
      );
    }
    const result: ReadyCheckResult = options.checkReady
      ? await options.checkReady()
      : {
          ready: Boolean(options.model),
          checks: {
            model: { ok: Boolean(options.model) },
          },
        };
    return c.json(
      {
        status: result.ready ? 'ready' : 'not_ready',
        checks: result.checks,
      },
      result.ready ? 200 : 503,
    );
  });

  app.get('/metrics', (c) => {
    if (apiKey) {
      const auth = c.req.header('authorization') || '';
      if (!verifyBearerToken(auth, apiKey)) {
        return c.json({ error: 'Unauthorized: missing or invalid Bearer token' }, 401);
      }
    }

    const usage = options.tracker?.totals();
    const mem = process.memoryUsage();
    const uptimeSeconds = (Date.now() - startedAt) / 1000;

    if (c.req.query('format') === 'json') {
      return c.json({
        uptimeSeconds,
        draining: isDraining,
        activeRuns: activeRuns.size,
        activeSessions: sessionManager.sessionCount,
        runs: { ...runCounters },
        llm: usage
          ? {
              steps: usage.steps,
              inputTokens: usage.inputTokens,
              outputTokens: usage.outputTokens,
              cacheReadTokens: usage.cacheReadTokens,
              cacheWriteTokens: usage.cacheWriteTokens,
              costUsd: usage.cost,
            }
          : null,
        memory: {
          rssBytes: mem.rss,
          heapUsedBytes: mem.heapUsed,
        },
      });
    }

    const lines = [
      '# HELP super_agent_uptime_seconds Process uptime in seconds.',
      '# TYPE super_agent_uptime_seconds gauge',
      `super_agent_uptime_seconds ${uptimeSeconds.toFixed(3)}`,
      '# HELP super_agent_active_runs Current in-flight agent runs.',
      '# TYPE super_agent_active_runs gauge',
      `super_agent_active_runs ${activeRuns.size}`,
      '# HELP super_agent_sessions_active Current active sessions in memory.',
      '# TYPE super_agent_sessions_active gauge',
      `super_agent_sessions_active ${sessionManager.sessionCount}`,
      '# HELP super_agent_runs_total Total agent runs partitioned by terminal status.',
      '# TYPE super_agent_runs_total counter',
      `super_agent_runs_total{status="completed"} ${runCounters.completed}`,
      `super_agent_runs_total{status="failed"} ${runCounters.failed}`,
      `super_agent_runs_total{status="cancelled"} ${runCounters.cancelled}`,
      `super_agent_runs_total{status="rejected"} ${runCounters.rejected}`,
      `super_agent_runs_total{status="rate_limited"} ${runCounters.rate_limited}`,
      '# HELP super_agent_llm_steps_total Total LLM steps recorded.',
      '# TYPE super_agent_llm_steps_total counter',
      `super_agent_llm_steps_total ${usage?.steps ?? 0}`,
      '# HELP super_agent_llm_input_tokens_total Total non-cached input tokens.',
      '# TYPE super_agent_llm_input_tokens_total counter',
      `super_agent_llm_input_tokens_total ${usage?.inputTokens ?? 0}`,
      '# HELP super_agent_llm_output_tokens_total Total output tokens.',
      '# TYPE super_agent_llm_output_tokens_total counter',
      `super_agent_llm_output_tokens_total ${usage?.outputTokens ?? 0}`,
      '# HELP super_agent_llm_cache_read_tokens_total Total prompt cache read tokens.',
      '# TYPE super_agent_llm_cache_read_tokens_total counter',
      `super_agent_llm_cache_read_tokens_total ${usage?.cacheReadTokens ?? 0}`,
      '# HELP super_agent_llm_cache_write_tokens_total Total prompt cache write tokens.',
      '# TYPE super_agent_llm_cache_write_tokens_total counter',
      `super_agent_llm_cache_write_tokens_total ${usage?.cacheWriteTokens ?? 0}`,
      '# HELP super_agent_llm_cost_usd_total Cumulative estimated LLM cost in USD.',
      '# TYPE super_agent_llm_cost_usd_total counter',
      `super_agent_llm_cost_usd_total ${(usage?.cost ?? 0).toFixed(6)}`,
      '# HELP super_agent_memory_rss_bytes Resident set size in bytes.',
      '# TYPE super_agent_memory_rss_bytes gauge',
      `super_agent_memory_rss_bytes ${mem.rss}`,
      '# HELP super_agent_memory_heap_used_bytes V8 heap used in bytes.',
      '# TYPE super_agent_memory_heap_used_bytes gauge',
      `super_agent_memory_heap_used_bytes ${mem.heapUsed}`,
      '',
    ];
    return c.text(lines.join('\n'), 200, {
      'Content-Type': 'text/plain; version=0.0.4; charset=utf-8',
    });
  });

  // ── 2. 安全中间件：CORS 白名单 + 请求体大小上限 + Bearer 常量时间鉴权 ───

  const corsOrigins = options.corsOrigins ?? [];
  if (corsOrigins.length > 0) {
    const allowedSet = new Set(corsOrigins);
    app.use(
      '/api/v1/*',
      cors({
        origin: (origin) => (allowedSet.has(origin) ? origin : ''),
        allowMethods: ['POST', 'GET', 'OPTIONS'],
        allowHeaders: ['Content-Type', 'Authorization'],
      }),
    );
  }

  const maxBodyBytes = options.maxBodyBytes ?? 256 * 1024;
  app.use(
    '/api/v1/*',
    bodyLimit({
      maxSize: maxBodyBytes,
      onError: (c) => c.json({ error: `Payload Too Large: body exceeds ${maxBodyBytes} bytes` }, 413),
    }),
  );

  app.use('/api/v1/*', async (c, next) => {
    if (!apiKey) {
      if (requireAuth) {
        return c.json({ error: 'Service Unavailable: API key authentication is not configured' }, 503);
      }
      await next();
      return;
    }
    const auth = c.req.header('authorization') || '';
    if (!verifyBearerToken(auth, apiKey)) {
      return c.json({ error: 'Unauthorized: missing or invalid Bearer token' }, 401);
    }
    await next();
  });

  // ── 3. 启动流式 Agent Run（SSE） ─────────────────────────────────────────

  app.post('/api/v1/sessions/:id/runs', async (c) => {
    if (isDraining) {
      return c.json({ error: 'Service Unavailable: server is shutting down' }, 503);
    }

    const sessionId = c.req.param('id');
    let body: { input?: string; role?: unknown; maxSteps?: number };
    try {
      body = await c.req.json();
    } catch {
      return c.json({ error: 'Invalid JSON body' }, 400);
    }

    if (body.role !== undefined) {
      return c.json(
        { error: 'Field "role" cannot be specified by client; role is controlled by server policy' },
        400,
      );
    }

    const inputText = typeof body.input === 'string' ? body.input.trim() : '';
    if (!inputText) {
      return c.json({ error: 'Field "input" must be a non-empty string' }, 400);
    }

    // 统一经由 TurnRunner 做入站护栏与 FinOps 限流校验
    const preflight = turnRunner.checkPreflight(sessionId, inputText);
    if (!preflight.allowed) {
      if (preflight.httpStatus === 429) {
        runCounters.rate_limited++;
      } else {
        runCounters.rejected++;
      }
      return c.json({ error: preflight.reason }, preflight.httpStatus ?? 400);
    }

    const runId = generateId('run');
    const ac = new AbortController();
    const runRecord: ActiveRun = {
      runId,
      sessionId,
      abortController: ac,
    };
    activeRuns.set(runId, runRecord);

    // 若客户端主动断开 SSE 连接，自动级联中断后台推理与子进程
    c.req.raw.signal?.addEventListener(
      'abort',
      () => {
        if (!ac.signal.aborted) ac.abort();
      },
      { once: true },
    );

    return streamSSE(c, async (stream) => {
      const emit = async (event: string, data: Record<string, unknown>) => {
        await stream.writeSSE({
          event,
          data: JSON.stringify({ runId, sessionId, ...data }),
        });
      };

      try {
        const result = await turnRunner.runTurn({
          sessionId,
          input: inputText,
          channel: 'http',
          runId,
          maxSteps: body.maxSteps,
          signal: ac.signal,
          silent: true,
          enableTrace: true,
          redactOutput: options.redactOutput ?? true,
          preflight,
          approvalTimeoutMs: options.approvalTimeoutMs ?? 60_000,
          onStart: async ({ traceId }) => {
            logger.info('run.started', { inputLength: inputText.length });
            await emit('run.started', { traceId });
          },
          createApprovalProvider: ({ trace }) => async (req, signal) => {
            const approvalId = generateId('appr');
            const apprSpan = await trace?.startSpan({
              name: `approve:${req.toolName}`,
              kind: 'approval',
              attributes: { approvalId, reason: req.reason },
            });
            // 关键时序：先登记 pendingApproval，再向 SSE 推送 approval.required，
            // 防止客户端收到事件后毫秒级回调 /approve 时遭遇竞态 404。
            const decisionPromise = new Promise<ApprovalResponse>((resolve) => {
              const onAbort = () => {
                if (runRecord.pendingApproval?.approvalId === approvalId) {
                  runRecord.pendingApproval = undefined;
                }
                resolve({ decision: 'deny', reason: '审批已超时或任务已取消' });
              };
              signal?.addEventListener('abort', onAbort, { once: true });

              runRecord.pendingApproval = {
                approvalId,
                toolName: req.toolName,
                resolve: (res) => {
                  signal?.removeEventListener('abort', onAbort);
                  resolve(res);
                },
              };
            });

            await emit('approval.required', {
              approvalId,
              toolName: req.toolName,
              reason: req.reason,
              input: req.input,
            });

            const decision = await decisionPromise;

            await apprSpan?.end({
              status: decision.decision === 'deny' ? 'cancelled' : 'completed',
              attributes: { decision: decision.decision },
            });
            return decision;
          },
          onEvent: (ev) => {
            if (ev.type === 'step-start') {
              void emit('step.started', { step: ev.step, maxSteps: ev.maxSteps });
            } else if (ev.type === 'text-delta') {
              void emit('text.delta', { text: ev.text });
            } else if (ev.type === 'tool-call') {
              void emit('tool.called', {
                toolCallId: ev.toolCallId,
                toolName: ev.toolName,
                input: ev.input,
              });
            } else if (ev.type === 'tool-result') {
              void emit('tool.completed', {
                toolCallId: ev.toolCallId,
                toolName: ev.toolName,
                output: ev.output,
              });
            } else if (ev.type === 'context-compacted') {
              void emit('context.compacted', { report: ev.report });
            } else if (ev.type === 'model-fallback') {
              void emit('model.fallback', {
                fromModel: ev.fromModel,
                toModel: ev.toModel,
                reason: ev.reason,
              });
            } else if (ev.type === 'step-finish') {
              void emit('step.finished', {
                step: ev.step,
                usage: ev.usage,
                cost: ev.cost,
              });
            }
          },
        });

        if (result.status === 'cancelled') {
          runCounters.cancelled++;
          logger.info('run.finished', { status: 'cancelled', stopReason: result.stopReason });
          await emit('run.cancelled', {
            reason: result.stopReason || 'aborted',
            traceId: result.traceId,
          });
        } else if (result.status === 'failed') {
          runCounters.failed++;
          logger.error('run.failed', { error: result.error, aborted: false });
          await emit('run.failed', { error: result.error, traceId: result.traceId });
        } else {
          runCounters.completed++;
          logger.info('run.finished', { status: 'completed', stopReason: result.stopReason });
          await emit('run.completed', {
            reason: result.stopReason || 'completed',
            traceId: result.traceId,
          });
        }
      } finally {
        activeRuns.delete(runId);
        notifyDrainIfIdle();
      }
    });
  });

  // ── 4. 取消在途 Run ──────────────────────────────────────────────────────

  app.post('/api/v1/runs/:runId/cancel', (c) => {
    const runId = c.req.param('runId');
    const run = activeRuns.get(runId);
    if (!run) {
      return c.json({ error: `Run not found or already finished: ${runId}` }, 404);
    }
    if (run.pendingApproval) {
      const pending = run.pendingApproval;
      run.pendingApproval = undefined;
      pending.resolve({ decision: 'deny', reason: '任务已被主动取消' });
    }
    run.abortController.abort();
    logger.info('run.cancel_requested', { runId, sessionId: run.sessionId });
    return c.json({ ok: true, runId, status: 'cancelling' });
  });

  // ── 5. 提交 HITL 人工审批决策 ────────────────────────────────────────────

  app.post('/api/v1/runs/:runId/approve', async (c) => {
    const runId = c.req.param('runId');
    const run = activeRuns.get(runId);
    if (!run || !run.pendingApproval) {
      return c.json({ error: `No pending approval for run: ${runId}` }, 404);
    }

    let body: { decision?: ApprovalDecision; reason?: string };
    try {
      body = await c.req.json();
    } catch {
      return c.json({ error: 'Invalid JSON body' }, 400);
    }

    const decision = body.decision;
    if (decision !== 'allow-once' && decision !== 'allow-session' && decision !== 'deny') {
      return c.json(
        { error: 'Field "decision" must be "allow-once", "allow-session", or "deny"' },
        400,
      );
    }

    const pending = run.pendingApproval;
    run.pendingApproval = undefined;
    pending.resolve({ decision, reason: body.reason });

    logger.info('run.approval_resolved', {
      runId,
      approvalId: pending.approvalId,
      toolName: pending.toolName,
      decision,
    });
    return c.json({ ok: true, runId, approvalId: pending.approvalId, decision });
  });

  const cancelAllRuns = () => {
    for (const run of activeRuns.values()) {
      run.pendingApproval?.resolve({ decision: 'deny', reason: '服务正在关闭' });
      run.pendingApproval = undefined;
      run.abortController.abort();
    }
  };

  return {
    app,
    sessionManager,
    getActiveRunCount: () => activeRuns.size,
    setDraining: (draining: boolean) => {
      isDraining = draining;
    },
    drain: async (timeoutMs = 20_000) => {
      isDraining = true;
      if (activeRuns.size === 0) {
        return { drainedCleanly: true, remaining: 0 };
      }
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          resolve();
        }, timeoutMs);
        drainWaiters.push(() => {
          clearTimeout(timer);
          resolve();
        });
      });
      const remaining = activeRuns.size;
      if (remaining > 0) {
        cancelAllRuns();
        return { drainedCleanly: false, remaining };
      }
      return { drainedCleanly: true, remaining: 0 };
    },
    cancelAllRuns,
    listen: (port: number, host = '127.0.0.1') => {
      return serve({
        fetch: app.fetch,
        port,
        hostname: host,
      });
    },
  };
}
