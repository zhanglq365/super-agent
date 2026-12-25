import { streamText, type ModelMessage } from 'ai';
import type { ToolScope } from '../tools/registry.js';
import { LoopDetector } from './loop-detection.js';
import { isRetryable, calculateDelay, sleep } from './retry.js';
import { UsageTracker, normalizeUsage, type StepUsage } from '../usage/tracker.js';
import type { LocalTraceRecorder } from '../trace/recorder.js';

const MAX_STEPS = 30;
const MAX_RETRIES = 3;
const TOKEN_BUDGET = 200000;

export type AgentLoopEvent =
  | { type: 'step-start'; step: number; maxSteps: number; isSummaryStep: boolean }
  | { type: 'text-delta'; text: string }
  | { type: 'tool-call'; toolCallId: string; toolName: string; input: unknown }
  | { type: 'tool-result'; toolCallId: string; toolName: string; output: unknown }
  | { type: 'loop-detected'; level: 'warning' | 'critical'; message: string }
  | { type: 'retry'; attempt: number; maxRetries: number; delayMs: number; error: unknown }
  | { type: 'step-finish'; step: number; usage: StepUsage; cost?: number }
  | { type: 'stopped'; reason: 'completed' | 'aborted' | 'loop-critical' | 'token-budget' | 'max-steps' };

export interface AgentLoopOptions {
  tracker?: UsageTracker;
  tag?: string;
  maxSteps?: number;
  signal?: AbortSignal;
  trace?: LocalTraceRecorder;
  sessionId?: string;
  /** 为 true 时抑制终端 stdout/console 直接打印，适用于后台通道、并发任务与静默测试 */
  silent?: boolean;
  /** 达到步数上限前最后一步是否强制总结（禁用工具调用），适用于子 Agent */
  summarizeOnMaxSteps?: boolean;
  detector?: LoopDetector;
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
  const prefix = tag ? `  ${tag} ` : '';
  const stepLimit = opts.maxSteps ?? MAX_STEPS;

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
    }

    onEvent?.({ type: 'step-start', step, maxSteps: stepLimit, isSummaryStep });
    await trace?.recordStepStarted({ step, system, messages });

    let hasToolCall = false;
    let fullText = '';
    let shouldBreak = false;
    const toolCallsById = new Map<string, { name: string; input: unknown }>();
    let stepResponse: any;
    let stepUsage: any;

    for (let attempt = 1; ; attempt++) {
      try {
        const result = streamText({
          model,
          system,
          tools: scope.toAISDKFormat({ signal, sessionId }),
          toolChoice: isSummaryStep ? 'none' : 'auto',
          messages,
          maxRetries: 0,
          abortSignal: signal,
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
        break;
      } catch (error) {
        await trace?.recordAttemptError(step, attempt, error);
        if (signal?.aborted || attempt > MAX_RETRIES || !isRetryable(error as Error)) {
          throw error;
        }
        const delay = calculateDelay(attempt);
        onEvent?.({ type: 'retry', attempt, maxRetries: MAX_RETRIES, delayMs: delay, error });
        log(`  [重试] 第 ${attempt}/${MAX_RETRIES} 次，${delay}ms 后...`);
        await sleep(delay);
        hasToolCall = false;
        fullText = '';
        shouldBreak = false;
        toolCallsById.clear();
      }
    }

    if (shouldBreak) {
      if (!tag) log('\n[循环检测触发，Agent 已停止]');
      onEvent?.({ type: 'stopped', reason: 'loop-critical' });
      return;
    }

    messages.push(...stepResponse!.messages);

    const norm = normalizeUsage(stepUsage);
    await trace?.recordStepCompleted({
      step,
      text: fullText,
      outputMessages: stepResponse!.messages,
      usage: norm,
    });
    const stepRecord = tracker?.record(model?.modelId || 'mock-model', norm);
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
