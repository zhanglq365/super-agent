import { streamText, type ModelMessage } from 'ai';
import type { ToolScope } from '../tools/registry.js';
import { LoopDetector } from './loop-detection.js';
import { isRetryable, calculateDelay, sleep } from './retry.js';
import { UsageTracker, normalizeUsage, type StepUsage } from '../usage/tracker.js';
import type { LocalTraceRecorder } from '../trace/recorder.js';
import { ContextGuard, type ContextGuardReport } from '../context/guard.js';

const MAX_STEPS = 30;
const MAX_RETRIES = 3;
const DEFAULT_STEP_TIMEOUT_MS = 90_000;
const TOKEN_BUDGET = 200000;

export type AgentLoopEvent =
  | { type: 'step-start'; step: number; maxSteps: number; isSummaryStep: boolean }
  | { type: 'text-delta'; text: string }
  | { type: 'tool-call'; toolCallId: string; toolName: string; input: unknown }
  | { type: 'tool-result'; toolCallId: string; toolName: string; output: unknown }
  | { type: 'loop-detected'; level: 'warning' | 'critical'; message: string }
  | { type: 'context-compacted'; report: ContextGuardReport }
  | { type: 'retry'; attempt: number; maxRetries: number; delayMs: number; error: unknown }
  | { type: 'model-fallback'; fromModel: string; toModel: string; reason: string }
  | {
      type: 'step-finish';
      step: number;
      usage: StepUsage;
      cost?: number;
      totalTokens?: number;
      tokenBudget?: number;
      hasToolCall?: boolean;
    }
  | { type: 'stopped'; reason: 'completed' | 'aborted' | 'loop-critical' | 'token-budget' | 'max-steps' };

export interface AgentLoopOptions {
  tracker?: UsageTracker;
  /** 主模型连续重试耗尽（429/5xx/超时）后自动切换的备用降级模型 */
  fallbackModel?: any;
  /** 专用于 ContextGuard 摘要压缩的低成本模型（如 flash/turbo） */
  summaryModel?: any;
  /** 单步最大重试次数（默认 3） */
  maxRetries?: number;
  /** 单步 LLM 调用超时毫秒数（默认 90000；0 表示不限时） */
  stepTimeoutMs?: number;
  maxSteps?: number;
  signal?: AbortSignal;
  trace?: LocalTraceRecorder;
  /** 父级 Span ID，用于将子 Agent 或工具触发的 agentLoop 挂接到同一棵 Trace 树下 */
  parentSpanId?: string;
  sessionId?: string;
  /** 达到步数上限前最后一步是否强制总结（禁用工具调用），适用于子 Agent */
  summarizeOnMaxSteps?: boolean;
  detector?: LoopDetector;
  timestamps?: Map<number, number>;
  contextGuard?: ContextGuard | false;
  onCompaction?: (info: { summary: string; keptMessages: ModelMessage[]; compressedCount: number }) => void;
  onEvent?: (event: AgentLoopEvent) => void;
}

/**
 * 纯净无头（Headless）Agent ReAct 状态机：
 * 零终端 stdout / ANSI 耦合，所有运行状态均通过 `onEvent` 发射结构化事件，
 * 终端展示由调用方按需挂载 `createCliLoopRenderer()` 适配器。
 */
export async function agentLoop(
  model: any,
  scope: ToolScope,
  messages: ModelMessage[],
  system: string,
  options: AgentLoopOptions = {},
): Promise<void> {
  const {
    tracker,
    signal,
    trace,
    summarizeOnMaxSteps = false,
    onEvent,
  } = options;
  const sessionId = options.sessionId ?? scope.getSessionId();

  let step = 0;
  let totalTokens = 0;
  const detector = options.detector ?? new LoopDetector();
  const guard =
    options.contextGuard === false ? undefined : (options.contextGuard ?? new ContextGuard());
  const stepLimit = options.maxSteps ?? MAX_STEPS;
  const retryLimit = options.maxRetries ?? MAX_RETRIES;
  const stepTimeoutMs = options.stepTimeoutMs ?? DEFAULT_STEP_TIMEOUT_MS;
  let activeModel = model;

  while (step < stepLimit) {
    if (signal?.aborted) {
      onEvent?.({ type: 'stopped', reason: 'aborted' });
      return;
    }
    step++;
    const isSummaryStep = summarizeOnMaxSteps && step === stepLimit && step > 1;

    if (isSummaryStep) {
      messages.push({
        role: 'user',
        content: '你已经收集了足够的信息。请直接输出文字总结，不要再调用任何工具。',
      });
    } else if (guard) {
      // 每步调用模型前先过水位线守卫：低水位零改动保 KV Cache，软水位清理旧工具输出，硬水位触发摘要
      const guardReport = await guard.beforeStep({
        model: options.summaryModel ?? activeModel,
        messages,
        system,
        timestamps: options.timestamps,
        signal,
      });
      if (guardReport.action !== 'none') {
        onEvent?.({ type: 'context-compacted', report: guardReport });
        // 触发摘要折叠后通知调用方追加 compaction 检查点，确保重启恢复时不用重读旧历史
        if (
          guardReport.action === 'summarized' &&
          guardReport.summary &&
          guardReport.keptMessages
        ) {
          options.onCompaction?.({
            summary: guardReport.summary,
            keptMessages: guardReport.keptMessages,
            compressedCount: guardReport.compressedCount,
          });
        }
      }
    }

    onEvent?.({ type: 'step-start', step, maxSteps: stepLimit, isSummaryStep });
    const stepSpan = trace
      ? await trace.startSpan({
          name: `step-${step}`,
          kind: 'llm',
          parentSpanId: options.parentSpanId,
          attributes: { step, isSummaryStep, messageCount: messages.length },
        })
      : undefined;
    await trace?.recordStepStarted({ step, system, messages, parentSpanId: options.parentSpanId });

    let hasToolCall = false;
    let fullText = '';
    let shouldBreak = false;
    const toolCallsById = new Map<string, { name: string; input: unknown }>();
    let stepResponse: any;
    let stepUsage: any;

    for (let attempt = 1; ; attempt++) {
      let stepTimedOut = false;
      let stepTimer: ReturnType<typeof setTimeout> | undefined;
      const stepTimeoutAc = stepTimeoutMs > 0 ? new AbortController() : undefined;
      if (stepTimeoutAc) {
        stepTimer = setTimeout(() => {
          stepTimedOut = true;
          stepTimeoutAc.abort();
        }, stepTimeoutMs);
      }
      const attemptSignal =
        signal && stepTimeoutAc
          ? AbortSignal.any([signal, stepTimeoutAc.signal])
          : (stepTimeoutAc?.signal ?? signal);

      try {
        const result = streamText({
          model: activeModel,
          system,
          tools: scope.toAISDKFormat({
            signal: attemptSignal,
            sessionId,
            trace,
            parentSpanId: stepSpan?.spanId ?? options.parentSpanId,
          }),
          toolChoice: isSummaryStep ? 'none' : 'auto',
          messages,
          maxRetries: 0,
          abortSignal: attemptSignal,
          providerOptions: { openai: { parallelToolCalls: true } },
          onError: () => {},
        });

        for await (const part of result.fullStream) {
          switch (part.type) {
            case 'text-delta':
              fullText += part.text;
              onEvent?.({ type: 'text-delta', text: part.text });
              break;

            case 'tool-call': {
              hasToolCall = true;
              toolCallsById.set(part.toolCallId, { name: part.toolName, input: part.input });
              onEvent?.({
                type: 'tool-call',
                toolCallId: part.toolCallId,
                toolName: part.toolName,
                input: part.input,
              });

              const detection = detector.detect(part.toolName, part.input);
              if (detection.stuck) {
                onEvent?.({
                  type: 'loop-detected',
                  level: detection.level,
                  message: detection.message,
                });
                if (detection.level === 'critical') {
                  shouldBreak = true;
                } else {
                  messages.push({
                    role: 'user' as const,
                    content: `[系统提醒] ${detection.message}。请换一个思路解决问题，不要重复同样的操作。`,
                  });
                }
              }
              detector.recordCall(part.toolName, part.input);
              break;
            }

            case 'tool-result': {
              onEvent?.({
                type: 'tool-result',
                toolCallId: part.toolCallId,
                toolName: part.toolName,
                output: part.output,
              });

              const matchedCall = toolCallsById.get(part.toolCallId);
              if (matchedCall) {
                detector.recordResult(matchedCall.name, matchedCall.input, part.output);
              }
              break;
            }
          }
        }

        stepResponse = await result.response;
        stepUsage = await result.usage;
        if (stepTimer) clearTimeout(stepTimer);
        break;
      } catch (rawError) {
        if (stepTimer) clearTimeout(stepTimer);
        const error =
          stepTimedOut && !signal?.aborted
            ? new Error(`LLM step timeout after ${stepTimeoutMs}ms`)
            : rawError;

        await trace?.recordAttemptError(step, attempt, error);
        const retryable = !signal?.aborted && isRetryable(error);
        if (retryable && attempt <= retryLimit) {
          const delay = calculateDelay(attempt);
          onEvent?.({ type: 'retry', attempt, maxRetries: retryLimit, delayMs: delay, error });
          await sleep(delay, signal);
          hasToolCall = false;
          fullText = '';
          shouldBreak = false;
          toolCallsById.clear();
          continue;
        }

        // 高可用模型降级：主模型重试耗尽且仍为可重试故障时，自动切换至 fallbackModel 续跑
        if (retryable && options.fallbackModel && activeModel !== options.fallbackModel) {
          const fromId = activeModel?.modelId || 'primary-model';
          const toId = options.fallbackModel?.modelId || 'fallback-model';
          const reason = error instanceof Error ? error.message : String(error);
          activeModel = options.fallbackModel;
          onEvent?.({ type: 'model-fallback', fromModel: fromId, toModel: toId, reason });
          hasToolCall = false;
          fullText = '';
          shouldBreak = false;
          toolCallsById.clear();
          attempt = 0;
          continue;
        }

        await stepSpan?.end({
          status: signal?.aborted ? 'cancelled' : 'failed',
          error,
        });
        throw error;
      }
    }

    if (shouldBreak) {
      onEvent?.({ type: 'stopped', reason: 'loop-critical' });
      return;
    }

    // 记录新追加消息的时间戳，供 ContextGuard 软水位的 TTL 修剪使用
    const startIdx = messages.length;
    messages.push(...stepResponse!.messages);
    if (options.timestamps) {
      const now = Date.now();
      for (let i = startIdx; i < messages.length; i++) {
        options.timestamps.set(i, now);
      }
    }

    const norm = normalizeUsage(stepUsage);
    // 用本步 API 返回的真实 Token 数校准水位线估算器
    guard?.afterStep(norm, stepResponse!.messages);
    await stepSpan?.end({
      status: 'completed',
      attributes: {
        inputTokens: norm.inputTokens,
        outputTokens: norm.outputTokens,
        cacheReadTokens: norm.cacheReadTokens,
      },
    });
    await trace?.recordStepCompleted({
      step,
      text: fullText,
      outputMessages: stepResponse!.messages,
      usage: norm,
      parentSpanId: options.parentSpanId,
    });
    const stepRecord = tracker?.record(activeModel?.modelId || 'mock-model', norm);
    totalTokens += norm.inputTokens + norm.outputTokens + norm.cacheReadTokens + norm.cacheWriteTokens;

    onEvent?.({
      type: 'step-finish',
      step,
      usage: norm,
      cost: stepRecord?.cost,
      totalTokens,
      tokenBudget: TOKEN_BUDGET,
      hasToolCall,
    });

    if (totalTokens > TOKEN_BUDGET) {
      onEvent?.({ type: 'stopped', reason: 'token-budget' });
      return;
    }

    if (!hasToolCall) {
      onEvent?.({ type: 'stopped', reason: 'completed' });
      return;
    }
  }

  if (step >= stepLimit) {
    onEvent?.({ type: 'stopped', reason: 'max-steps' });
  }
}
