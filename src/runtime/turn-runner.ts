import type { ModelMessage } from 'ai';
import type { ToolRegistry } from '../tools/registry.js';
import type { SystemPromptBuildContext } from '../agents/spawn.js';
import type { UsageTracker } from '../usage/tracker.js';
import type { ApprovalProvider } from '../security/approval.js';
import type { Role } from '../security/roles.js';
import type { SessionManager, ManagedSession } from '../session/manager.js';
import { agentLoop, type AgentLoopEvent } from '../agent/loop.js';
import { createCliLoopRenderer } from '../agent/cli-renderer.js';
import { LocalTraceRecorder } from '../trace/recorder.js';
import {
  checkInputGuardrail,
  redactSensitiveOutput,
  StreamingRedactor,
  type FinOpsGuard,
} from '../security/guardrails.js';
import { logger, runWithLogContext } from '../observability/logger.js';

/** 从消息列表中提取最后一条 assistant 文本内容 */
export function extractLastAssistantText(messages: ModelMessage[]): string | null {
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

export interface TurnRunnerDeps {
  model: any;
  fallbackModel?: any;
  summaryModel?: any;
  registry: ToolRegistry;
  sessionManager: SessionManager;
  buildSystem: (ctx?: SystemPromptBuildContext) => string;
  tracker?: UsageTracker;
  finOpsGuard?: FinOpsGuard;
  maxInputChars?: number;
  redactOutput?: boolean;
  traceDir?: string;
  enableTrace?: boolean;
  defaultApprovalTimeoutMs?: number;
}

export interface TurnPreflightResult {
  allowed: boolean;
  httpStatus?: 400 | 429;
  reason?: string;
  warnings: string[];
  degradeToFallback: boolean;
}

export interface RunTurnRequest {
  sessionId: string;
  input: string;
  channel?: string;
  runId?: string;
  role?: Role;
  maxSteps?: number;
  signal?: AbortSignal;
  silent?: boolean;
  tag?: string;
  enableTrace?: boolean;
  redactOutput?: boolean;
  /** 若调用方已提前执行 checkPreflight，可传此标记避免重复扣减 RPM */
  preflight?: TurnPreflightResult;
  /** 为本次 Turn 临时挂载审批器（结束后自动还原） */
  approvalProvider?: ApprovalProvider;
  createApprovalProvider?: (ctx: {
    session: ManagedSession;
    trace?: LocalTraceRecorder;
  }) => ApprovalProvider;
  approvalTimeoutMs?: number;
  /** 进入串行会话锁并创建 Trace 后、运行模型前触发 */
  onStart?: (ctx: {
    session: ManagedSession;
    trace?: LocalTraceRecorder;
    traceId?: string;
  }) => void | Promise<void>;
  onEvent?: (event: AgentLoopEvent) => void;
}

export interface TurnResult {
  status: 'completed' | 'cancelled' | 'rejected' | 'rate_limited' | 'failed';
  replyText: string;
  stopReason?: string;
  traceId?: string;
  traceFilePath?: string;
  warnings: string[];
  error?: string;
}

export interface TurnRunner {
  readonly sessionManager: SessionManager;
  checkPreflight(sessionId: string, input: string): TurnPreflightResult;
  runTurn(req: RunTurnRequest): Promise<TurnResult>;
}

/**
 * 单轮对话执行引擎（深模块）：
 * 统一收敛入站护栏、FinOps 限流与软配额降级、Per-Session 串行队列、
 * Prompt 构建、Trace/Log 关联、Compaction 持久化游标、模型降级与出站脱敏。
 */
export function createTurnRunner(deps: TurnRunnerDeps): TurnRunner {
  const defaultRedact = deps.redactOutput ?? true;
  const defaultEnableTrace = deps.enableTrace ?? true;

  const checkPreflight = (sessionId: string, input: string): TurnPreflightResult => {
    const inputCheck = checkInputGuardrail(input, {
      maxInputChars: deps.maxInputChars,
    });
    if (!inputCheck.allowed) {
      return {
        allowed: false,
        httpStatus: 400,
        reason: inputCheck.reason,
        warnings: inputCheck.warnings,
        degradeToFallback: false,
      };
    }
    if (inputCheck.warnings.length > 0) {
      logger.warn('guardrail.input_warning', { sessionId, warnings: inputCheck.warnings });
    }

    const finOpsDecision = deps.finOpsGuard?.checkAndConsumeRequest(sessionId);
    if (finOpsDecision && !finOpsDecision.allowed) {
      logger.warn('finops.quota_rejected', { sessionId, reason: finOpsDecision.reason });
      return {
        allowed: false,
        httpStatus: 429,
        reason: finOpsDecision.reason,
        warnings: inputCheck.warnings,
        degradeToFallback: false,
      };
    }

    return {
      allowed: true,
      warnings: inputCheck.warnings,
      degradeToFallback: Boolean(finOpsDecision?.degradeToFallback),
    };
  };

  const runTurn = async (req: RunTurnRequest): Promise<TurnResult> => {
    const preflight = req.preflight ?? checkPreflight(req.sessionId, req.input);
    if (!preflight.allowed) {
      return {
        status: preflight.httpStatus === 429 ? 'rate_limited' : 'rejected',
        replyText: '',
        warnings: preflight.warnings,
        error: preflight.reason,
      };
    }

    const runModel =
      preflight.degradeToFallback && deps.fallbackModel ? deps.fallbackModel : deps.model;
    const shouldTrace = req.enableTrace ?? defaultEnableTrace;
    const shouldRedact = req.redactOutput ?? defaultRedact;

    return deps.sessionManager.runExclusive(req.sessionId, async (session) => {
      if (req.role) {
        session.toolScope.setRole(req.role);
      }

      const ac = new AbortController();
      const onExternalAbort = () => {
        if (!ac.signal.aborted) ac.abort();
      };
      if (req.signal) {
        if (req.signal.aborted) {
          ac.abort();
        } else {
          req.signal.addEventListener('abort', onExternalAbort, { once: true });
        }
      }

      const trace = shouldTrace
        ? await LocalTraceRecorder.start({
            directory: deps.traceDir,
            sessionId: req.sessionId,
            model: runModel?.modelId || 'unknown',
            channel: req.channel,
          })
        : undefined;

      const prevApprover = session.toolScope.getApprovalProvider();
      const customApprover =
        req.createApprovalProvider?.({ session, trace }) ?? req.approvalProvider;
      if (customApprover) {
        session.toolScope.setApprovalProvider(
          customApprover,
          req.approvalTimeoutMs ?? deps.defaultApprovalTimeoutMs ?? 60_000,
        );
      }

      session.activeAbort = ac;

      try {
        return await runWithLogContext(
          {
            traceId: trace?.traceId,
            runId: req.runId,
            sessionId: req.sessionId,
            channel: req.channel,
          },
          async (): Promise<TurnResult> => {
            await req.onStart?.({ session, trace, traceId: trace?.traceId });

            const userMsg: ModelMessage = { role: 'user', content: req.input };
            session.messages.push(userMsg);
            session.timestamps.set(session.messages.length - 1, Date.now());
            session.store?.append(userMsg);

            const system = deps.buildSystem({
              scope: session.toolScope,
              sessionId: req.sessionId,
              messageCount: session.messages.length,
            });

            // 持久化游标：若本轮中途触发 compaction 检查点，keptMessages 已随检查点整段写入，
            // 重置游标至 keptMessages.length 可避免结束时重复 append 同一批消息。
            let persistedCursor = session.messages.length;
            let stopReason = 'completed';
            const cliRenderer = !req.silent
              ? createCliLoopRenderer({ tag: req.tag })
              : undefined;
            const streamRedactor = shouldRedact ? new StreamingRedactor() : undefined;
            const emitOutEvent = (ev: AgentLoopEvent) => {
              cliRenderer?.(ev);
              req.onEvent?.(ev);
            };
            const flushRedactedText = () => {
              if (!streamRedactor || (!req.onEvent && !cliRenderer)) return;
              const remaining = streamRedactor.flush();
              if (remaining) {
                emitOutEvent({ type: 'text-delta', text: remaining });
              }
            };

            try {
              await agentLoop(runModel, session.toolScope, session.messages, system, {
                tracker: deps.tracker,
                fallbackModel: deps.fallbackModel,
                summaryModel: deps.summaryModel,
                trace,
                maxSteps: req.maxSteps,
                signal: ac.signal,
                sessionId: req.sessionId,
                timestamps: session.timestamps,
                contextGuard: session.contextGuard,
                onCompaction: ({ summary, keptMessages }) => {
                  session.store?.appendCompaction(summary, keptMessages);
                  persistedCursor = keptMessages.length;
                },
                onEvent: (ev) => {
                  if (ev.type === 'step-finish' && ev.cost) {
                    deps.finOpsGuard?.recordCost(req.sessionId, ev.cost);
                  }
                  if (ev.type === 'stopped') {
                    stopReason = ev.reason;
                  }
                  if (!req.onEvent && !cliRenderer) return;
                  if (streamRedactor && ev.type === 'text-delta') {
                    const safeChunk = streamRedactor.push(ev.text);
                    if (safeChunk) {
                      emitOutEvent({ ...ev, text: safeChunk });
                    }
                    return;
                  }
                  flushRedactedText();
                  if (shouldRedact && ev.type === 'tool-result' && typeof ev.output === 'string') {
                    emitOutEvent({ ...ev, output: redactSensitiveOutput(ev.output) });
                    return;
                  }
                  emitOutEvent(ev);
                },
              });
              flushRedactedText();

              const newMessages = session.messages.slice(persistedCursor);
              session.store?.appendAll(newMessages);

              const cancelled = ac.signal.aborted || stopReason === 'aborted';
              await trace?.finish(cancelled ? 'cancelled' : 'completed');

              const rawReply = extractLastAssistantText(session.messages) ?? '';
              const replyText = shouldRedact ? redactSensitiveOutput(rawReply) : rawReply;

              return {
                status: cancelled ? 'cancelled' : 'completed',
                replyText,
                stopReason,
                traceId: trace?.traceId,
                traceFilePath: trace?.filePath,
                warnings: preflight.warnings,
              };
            } catch (err) {
              const isAborted = ac.signal.aborted;
              const msg = err instanceof Error ? err.message : String(err);
              await trace?.finish(isAborted ? 'cancelled' : 'failed', err);
              return {
                status: isAborted ? 'cancelled' : 'failed',
                replyText: '',
                stopReason: isAborted ? 'aborted' : 'error',
                traceId: trace?.traceId,
                traceFilePath: trace?.filePath,
                warnings: preflight.warnings,
                error: msg,
              };
            }
          },
        );
      } finally {
        req.signal?.removeEventListener('abort', onExternalAbort);
        if (customApprover) {
          session.toolScope.setApprovalProvider(prevApprover);
        }
        if (session.activeAbort === ac) {
          session.activeAbort = undefined;
        }
      }
    });
  };

  return {
    sessionManager: deps.sessionManager,
    checkPreflight,
    runTurn,
  };
}
