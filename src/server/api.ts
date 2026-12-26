import { Hono } from 'hono';
import { streamSSE } from 'hono/streaming';
import { serve, type ServerType } from '@hono/node-server';
import type { ModelMessage } from 'ai';
import type { ToolRegistry } from '../tools/registry.js';
import type { SystemPromptBuildContext } from '../agents/spawn.js';
import type { Role } from '../security/roles.js';
import type { ApprovalDecision, ApprovalResponse } from '../security/approval.js';
import type { UsageTracker } from '../usage/tracker.js';
import { SessionManager } from '../session/manager.js';
import { agentLoop } from '../agent/loop.js';
import { LocalTraceRecorder } from '../trace/recorder.js';
import { logger, runWithLogContext } from '../observability/logger.js';
import {
  checkInputGuardrail,
  redactSensitiveOutput,
  type FinOpsGuard,
} from '../security/guardrails.js';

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
  tracker?: UsageTracker;
  /** 可选 AI FinOps 限流与日度成本配额守卫 */
  finOpsGuard?: FinOpsGuard;
  /** 单次最大输入字符数（默认 32000） */
  maxInputChars?: number;
  /** 是否对 SSE 出站文本做敏感凭据脱敏（默认 true） */
  redactOutput?: boolean;
  /** 可选 Bearer API Key；配置后所有 /api/v1/* 请求必须携带 Authorization: Bearer <apiKey> */
  apiKey?: string;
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

/**
 * 构建生产级 Agent HTTP + SSE 服务网关（基于 Hono）：
 * - GET  /healthz                       存活探针
 * - GET  /readyz                        就绪探针
 * - POST /api/v1/sessions/:id/runs      SSE 流式执行接口（输出结构化事件流）
 * - POST /api/v1/runs/:runId/cancel     实时中断在途推理与子进程
 * - POST /api/v1/runs/:runId/approve    提交 HITL 人工审批决策并唤醒挂起任务
 */
export function createAgentApiServer(options: AgentApiServerOptions): AgentApiRuntime {
  const startedAt = Date.now();
  const app = new Hono();
  const activeRuns = new Map<string, ActiveRun>();
  let isDraining = false;
  const drainWaiters: Array<() => void> = [];

  const notifyDrainIfIdle = () => {
    if (activeRuns.size === 0 && drainWaiters.length > 0) {
      for (const resolve of drainWaiters.splice(0)) resolve();
    }
  };

  const sessionManager =
    options.sessionManager ??
    new SessionManager({
      registry: options.registry,
      baseDir: options.baseDir ?? '.',
      defaultRole: options.defaultRole,
      persist: options.persistSessions ?? true,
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

  // ── 2. Bearer API Key 鉴权中间件（保护 /api/v1/*） ──────────────────────

  app.use('/api/v1/*', async (c, next) => {
    if (!options.apiKey) {
      await next();
      return;
    }
    const auth = c.req.header('authorization') || '';
    if (auth !== `Bearer ${options.apiKey}`) {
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
    let body: { input?: string; role?: Role; maxSteps?: number };
    try {
      body = await c.req.json();
    } catch {
      return c.json({ error: 'Invalid JSON body' }, 400);
    }

    const inputText = typeof body.input === 'string' ? body.input.trim() : '';
    if (!inputText) {
      return c.json({ error: 'Field "input" must be a non-empty string' }, 400);
    }

    // 入站护栏校验（长度限制 + 注入告警）
    const inputCheck = checkInputGuardrail(inputText, {
      maxInputChars: options.maxInputChars,
    });
    if (!inputCheck.allowed) {
      return c.json({ error: inputCheck.reason }, 400);
    }
    if (inputCheck.warnings.length > 0) {
      logger.warn('guardrail.input_warning', { sessionId, warnings: inputCheck.warnings });
    }

    // AI FinOps 限流与日度预算检查
    const finOpsDecision = options.finOpsGuard?.checkAndConsumeRequest(sessionId);
    if (finOpsDecision && !finOpsDecision.allowed) {
      logger.warn('finops.quota_rejected', { sessionId, reason: finOpsDecision.reason });
      return c.json({ error: finOpsDecision.reason }, 429);
    }
    const runModel =
      finOpsDecision?.degradeToFallback && options.fallbackModel
        ? options.fallbackModel
        : options.model;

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
        await sessionManager.runExclusive(sessionId, async (session) => {
          if (body.role) {
            session.toolScope.setRole(body.role);
          }

          const trace = await LocalTraceRecorder.start({
            directory: options.traceDir,
            sessionId,
            model: options.model?.modelId || 'unknown',
            channel: 'http',
          });

          await runWithLogContext(
            { traceId: trace.traceId, runId, sessionId, channel: 'http' },
            async () => {
              logger.info('run.started', { inputLength: inputText.length });
              await emit('run.started', { traceId: trace.traceId });

              const userMsg: ModelMessage = { role: 'user', content: inputText };
              session.messages.push(userMsg);
              session.timestamps.set(session.messages.length - 1, Date.now());
              session.store?.append(userMsg);

              const system = options.buildSystem({
                scope: session.toolScope,
                sessionId,
                messageCount: session.messages.length,
              });

              let persistedCursor = session.messages.length;
              session.activeAbort = ac;

              // 为本次 HTTP Run 挂载基于 SSE 通知 + /approve 唤醒的异步 HITL 审批器
              const prevApprover = session.toolScope.getApprovalProvider();
              session.toolScope.setApprovalProvider(
                async (req, signal) => {
                  const approvalId = generateId('appr');
                  const apprSpan = await trace.startSpan({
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

                  await apprSpan.end({
                    status: decision.decision === 'deny' ? 'cancelled' : 'completed',
                    attributes: { decision: decision.decision },
                  });
                  return decision;
                },
                options.approvalTimeoutMs ?? 60_000,
              );

              let stopReason: string = 'completed';
              const shouldRedact = options.redactOutput ?? true;
              try {
                await agentLoop(
                  runModel,
                  session.toolScope,
                  session.messages,
                  system,
                  {
                    tracker: options.tracker,
                    fallbackModel: options.fallbackModel,
                    summaryModel: options.summaryModel,
                    trace,
                    maxSteps: body.maxSteps,
                    signal: ac.signal,
                    sessionId,
                    silent: true,
                    timestamps: session.timestamps,
                    contextGuard: session.contextGuard,
                    onCompaction: ({ summary, keptMessages }) => {
                      session.store?.appendCompaction(summary, keptMessages);
                      persistedCursor = keptMessages.length;
                    },
                    onEvent: (ev) => {
                      if (ev.type === 'step-start') {
                        void emit('step.started', { step: ev.step, maxSteps: ev.maxSteps });
                      } else if (ev.type === 'text-delta') {
                        const safeText = shouldRedact ? redactSensitiveOutput(ev.text) : ev.text;
                        void emit('text.delta', { text: safeText });
                      } else if (ev.type === 'tool-call') {
                        void emit('tool.called', {
                          toolCallId: ev.toolCallId,
                          toolName: ev.toolName,
                          input: ev.input,
                        });
                      } else if (ev.type === 'tool-result') {
                        const safeOutput =
                          shouldRedact && typeof ev.output === 'string'
                            ? redactSensitiveOutput(ev.output)
                            : ev.output;
                        void emit('tool.completed', {
                          toolCallId: ev.toolCallId,
                          toolName: ev.toolName,
                          output: safeOutput,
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
                        if (ev.cost) {
                          options.finOpsGuard?.recordCost(sessionId, ev.cost);
                        }
                        void emit('step.finished', {
                          step: ev.step,
                          usage: ev.usage,
                          cost: ev.cost,
                        });
                      } else if (ev.type === 'stopped') {
                        stopReason = ev.reason;
                      }
                    },
                  },
                );

                const newMessages = session.messages.slice(persistedCursor);
                session.store?.appendAll(newMessages);

                const traceStatus =
                  ac.signal.aborted || stopReason === 'aborted' ? 'cancelled' : 'completed';
                await trace.finish(traceStatus);
                logger.info('run.finished', { status: traceStatus, stopReason });

                if (traceStatus === 'cancelled') {
                  await emit('run.cancelled', { reason: stopReason, traceId: trace.traceId });
                } else {
                  await emit('run.completed', { reason: stopReason, traceId: trace.traceId });
                }
              } catch (err) {
                const isAborted = ac.signal.aborted;
                const msg = err instanceof Error ? err.message : String(err);
                await trace.finish(isAborted ? 'cancelled' : 'failed', err);
                logger.error('run.failed', { error: msg, aborted: isAborted });

                if (isAborted) {
                  await emit('run.cancelled', { reason: 'aborted', traceId: trace.traceId });
                } else {
                  await emit('run.failed', { error: msg, traceId: trace.traceId });
                }
              } finally {
                session.toolScope.setApprovalProvider(prevApprover);
                if (session.activeAbort === ac) {
                  session.activeAbort = undefined;
                }
              }
            },
          );
        });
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
