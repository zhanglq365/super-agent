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
  | { type: 'step-finish'; step: number; usage: StepUsage; cost?: number }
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
  tag?: string;
  maxSteps?: number;
  signal?: AbortSignal;
  trace?: LocalTraceRecorder;
  /** 父级 Span ID，用于将子 Agent 或工具触发的 agentLoop 挂接到同一棵 Trace 树下 */
  parentSpanId?: string;
  sessionId?: string;
  /** 为 true 时抑制终端 stdout/console 直接打印，适用于后台通道、并发任务与静默测试 */
  silent?: boolean;
  /** 达到步数上限前最后一步是否强制总结（禁用工具调用），适用于子 Agent */
  summarizeOnMaxSteps?: boolean;
  detector?: LoopDetector;
  timestamps?: Map<number, number>;
  contextGuard?: ContextGuard | false;
  onCompaction?: (info: { summary: string; keptMessages: ModelMessage[]; compressedCount: number }) => void;
  onEvent?: (event: AgentLoopEvent) => void;
}

function resolveOptions(
  optionsOrTracker?: AgentLoopOptions | UsageTracker,
  tag?: string,
  maxSteps?: number,
  signal?: AbortSignal,
  trace?: LocalTraceRecorder,
): AgentLoopOptions {
  if (
    optionsOrTracker &&
    !(optionsOrTracker instanceof UsageTracker) &&
    typeof (optionsOrTracker as any).record !== 'function'
  ) {
    return optionsOrTracker as AgentLoopOptions;
  }
  return {
    tracker: optionsOrTracker as UsageTracker | undefined,
    tag,
    maxSteps,
    signal,
    trace,
  };
}

export async function agentLoop(
  model: any,
  scope: ToolScope,
  messages: ModelMessage[],
  system: string,
  options?: AgentLoopOptions,
): Promise<void>;
export async function agentLoop(
  model: any,
  scope: ToolScope,
  messages: ModelMessage[],
  system: string,
  tracker?: UsageTracker,
  tag?: string,
  maxSteps?: number,
  signal?: AbortSignal,
  trace?: LocalTraceRecorder,
): Promise<void>;
export async function agentLoop(
  model: any,
  scope: ToolScope,
  messages: ModelMessage[],
  system: string,
  optionsOrTracker?: AgentLoopOptions | UsageTracker,
  tagArg?: string,
  maxStepsArg?: number,
  signalArg?: AbortSignal,
  traceArg?: LocalTraceRecorder,
): Promise<void> {
  const opts = resolveOptions(optionsOrTracker, tagArg, maxStepsArg, signalArg, traceArg);
  const {
    tracker,
    tag,
    signal,
    trace,
    silent = false,
    summarizeOnMaxSteps = false,
    onEvent,
  } = opts;
  const sessionId = opts.sessionId ?? scope.getSessionId();

  let step = 0;
  let totalTokens = 0;
  const detector = opts.detector ?? new LoopDetector();
  const guard = opts.contextGuard === false ? undefined : (opts.contextGuard ?? new ContextGuard());
  const prefix = tag ? `  ${tag} ` : '';
  const stepLimit = opts.maxSteps ?? MAX_STEPS;
  const retryLimit = opts.maxRetries ?? MAX_RETRIES;
  const stepTimeoutMs = opts.stepTimeoutMs ?? DEFAULT_STEP_TIMEOUT_MS;
  let activeModel = model;

  const log = (msg: string) => {
    if (!silent) console.log(msg);
  };

  while (step < stepLimit) {
    if (signal?.aborted) {
      if (tag) log(`${prefix}已取消`);
      onEvent?.({ type: 'stopped', reason: 'aborted' });
      return;
    }
    step++;
    const isSummaryStep = summarizeOnMaxSteps && step === stepLimit && step > 1;

    if (tag) {
      log(`${prefix}Step ${step}/${stepLimit}${isSummaryStep ? ' (总结)' : ''}`);
    } else {
      log(`\n--- Step ${step} ---`);
    }

    if (isSummaryStep) {
      messages.push({
        role: 'user',
        content: '你已经收集了足够的信息。请直接输出文字总结，不要再调用任何工具。',
      });
    } else if (guard) {
      // 每步调用模型前先过水位线守卫：低水位零改动保 KV Cache，软水位清理旧工具输出，硬水位触发摘要
      const guardReport = await guard.beforeStep({
        model: opts.summaryModel ?? activeModel,
        messages,
        system,
        timestamps: opts.timestamps,
        signal,
      });
      if (guardReport.action !== 'none') {
        onEvent?.({ type: 'context-compacted', report: guardReport });
        log(
          `  [ContextGuard:${guardReport.action}] ~${guardReport.beforeTokens} → ~${guardReport.afterTokens} tokens` +
            (guardReport.microCleared > 0 ? ` · 清理旧工具输出 ${guardReport.microCleared} 条` : '') +
            (guardReport.compressedCount > 0 ? ` · 摘要折叠 ${guardReport.compressedCount} 条消息` : ''),
        );
        // 触发摘要折叠后通知调用方追加 compaction 检查点，确保重启恢复时不用重读旧历史
        if (
          guardReport.action === 'summarized' &&
          guardReport.summary &&
          guardReport.keptMessages
        ) {
          opts.onCompaction?.({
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
          parentSpanId: opts.parentSpanId,
          attributes: { step, isSummaryStep, messageCount: messages.length },
        })
      : undefined;
    await trace?.recordStepStarted({ step, system, messages, parentSpanId: opts.parentSpanId });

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
            parentSpanId: stepSpan?.spanId ?? opts.parentSpanId,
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
              if (!silent && !tag) process.stdout.write(part.text);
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

              if (tag) {
                const argsPreview = JSON.stringify(part.input).slice(0, 80);
                log(`${prefix}调用 ${part.toolName}(${argsPreview})`);
              } else {
                log(`  [调用: ${part.toolName}(${JSON.stringify(part.input)})]`);
              }

              const detection = detector.detect(part.toolName, part.input);
              if (detection.stuck) {
                log(`  ${detection.message}`);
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
              const output = typeof part.output === 'string' ? part.output : JSON.stringify(part.output);
              const isSubAgent = part.toolName === 'spawn_agent';
              const preview = isSubAgent ? output : (output.length > 120 ? output.slice(0, 120) + '...' : output);
              if (!tag) log(`  [结果: ${part.toolName}] ${preview}`);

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
          log(`  [重试] 第 ${attempt}/${retryLimit} 次，${delay}ms 后...`);
          await sleep(delay, signal);
          hasToolCall = false;
          fullText = '';
          shouldBreak = false;
          toolCallsById.clear();
          continue;
        }

        // 高可用模型降级：主模型重试耗尽且仍为可重试故障时，自动切换至 fallbackModel 续跑
        if (retryable && opts.fallbackModel && activeModel !== opts.fallbackModel) {
          const fromId = activeModel?.modelId || 'primary-model';
          const toId = opts.fallbackModel?.modelId || 'fallback-model';
          const reason = error instanceof Error ? error.message : String(error);
          activeModel = opts.fallbackModel;
          onEvent?.({ type: 'model-fallback', fromModel: fromId, toModel: toId, reason });
          log(`  [模型降级] ${fromId} 连续失败，已自动切换至备用模型 ${toId}`);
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
      if (!tag) log('\n[循环检测触发，Agent 已停止]');
      onEvent?.({ type: 'stopped', reason: 'loop-critical' });
      return;
    }

    // 记录新追加消息的时间戳，供 ContextGuard 软水位的 TTL 修剪使用
    const startIdx = messages.length;
    messages.push(...stepResponse!.messages);
    if (opts.timestamps) {
      const now = Date.now();
      for (let i = startIdx; i < messages.length; i++) {
        opts.timestamps.set(i, now);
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
      parentSpanId: opts.parentSpanId,
    });
    const stepRecord = tracker?.record(activeModel?.modelId || 'mock-model', norm);
    onEvent?.({ type: 'step-finish', step, usage: norm, cost: stepRecord?.cost });
    totalTokens += norm.inputTokens + norm.outputTokens + norm.cacheReadTokens + norm.cacheWriteTokens;

    if (!tag && stepRecord && (norm.cacheReadTokens > 0 || norm.cacheWriteTokens > 0)) {
      const cacheTag = norm.cacheReadTokens > 0 ? `\x1b[38;5;36m✓ cache hit\x1b[0m` : `\x1b[38;5;220m✎ cache write\x1b[0m`;
      const detail = norm.cacheReadTokens > 0 ? `read ${norm.cacheReadTokens}` : `write ${norm.cacheWriteTokens}`;
      log(`  [${cacheTag}] ${detail} tokens · 本步 $${stepRecord.cost.toFixed(5)}`);
    }

    if (!tag && totalTokens > TOKEN_BUDGET * 0.9) {
      log(`  [Token] ${totalTokens}/${TOKEN_BUDGET} (${Math.round(totalTokens / TOKEN_BUDGET * 100)}%)`);
    }
    if (totalTokens > TOKEN_BUDGET) {
      if (!tag) log('\n[Token 预算耗尽]');
      onEvent?.({ type: 'stopped', reason: 'token-budget' });
      return;
    }

    if (!hasToolCall) {
      if (!tag && fullText) log('');
      onEvent?.({ type: 'stopped', reason: 'completed' });
      return;
    }

    if (!tag) log('  → 继续下一步...');
  }

  if (step >= stepLimit) {
    if (tag) {
      log(`${prefix}达到步数上限 (${stepLimit})`);
    } else {
      log('\n[达到最大步数]');
    }
    onEvent?.({ type: 'stopped', reason: 'max-steps' });
  }
}
