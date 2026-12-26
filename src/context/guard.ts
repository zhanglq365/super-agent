import type { ModelMessage } from 'ai';
import type { StepUsage } from '../usage/tracker.js';
import {
  TokenTracker,
  estimateCharsTokens,
  estimateMessageTokens,
  ttlPrune,
} from './defense.js';
import { microcompact, summarize } from './compressor.js';
import { textToolResultOutput, toolResultOutputToText } from './tool-result-output.js';

export interface ContextGuardConfig {
  /** 模型上下文总窗口大小（默认 200,000 tokens） */
  windowTokens: number;
  /** 软水位比例（默认 0.60）：低于该水位绝不改写历史消息以保护 KV Cache；达到后批量执行 TTL 修剪 + Microcompact */
  microcompactRatio: number;
  /** 硬水位比例（默认 0.75）：Microcompact 后仍超该水位时，触发协议安全的 LLM 结构化摘要 */
  summarizeRatio: number;
  /** 单条新增工具输出的最大字符上限（默认 40,000 chars），防止单次超大输出直接撑爆下一步 */
  maxSingleToolResultChars: number;
  /** Microcompact 时保留最近几条完整工具结果（默认 3） */
  keepRecentToolResults: number;
  /** Summarize 时保留最近几条完整对话消息（默认 6） */
  keepRecentMessages: number;
  /** 达到软水位时是否结合消息时间戳执行 TTL 修剪（默认 true） */
  enableTtlPrune: boolean;
}

const DEFAULT_GUARD_CONFIG: ContextGuardConfig = {
  windowTokens: 200_000,
  microcompactRatio: 0.60,
  summarizeRatio: 0.75,
  maxSingleToolResultChars: 40_000,
  keepRecentToolResults: 3,
  keepRecentMessages: 6,
  enableTtlPrune: true,
};

export interface ContextGuardReport {
  action: 'none' | 'microcompacted' | 'summarized';
  beforeTokens: number;
  afterTokens: number;
  singleTruncated: number;
  microCleared: number;
  ttlPruned: number;
  compressedCount: number;
  summary?: string;
  keptMessages?: ModelMessage[];
}

function estimatePromptTokens(system: string, messages: ModelMessage[]): number {
  return estimateCharsTokens(system.length) + estimateMessageTokens(messages);
}

/**
 * Stage 0 兜底截断：仅对刚追加到消息流**尾部**的超大单条工具结果做 60/40 头尾截断。
 *
 * 为什么要限制在最后一条？
 * 因为大模型 KV Cache 按前缀匹配，修改早期历史消息会连带击穿该位置之后的全部缓存；
 * 而最新追加的 tool-result 尚未进入缓存，在发送前截断它既能防单次爆窗，又零缓存损耗。
 */
function capRecentOversizedToolResult(
  messages: ModelMessage[],
  maxChars: number,
): number {
  if (messages.length === 0) return 0;
  const lastIdx = messages.length - 1;
  const last = messages[lastIdx];
  if (last.role !== 'tool' || !Array.isArray(last.content)) return 0;

  let truncated = 0;
  const newContent = last.content.map((part: any) => {
    if (!part.output) return part;
    const text = toolResultOutputToText(part.output);
    if (text.length <= maxChars) return part;

    truncated++;
    // 保留 60% 头部（通常含文件声明、命令起始）和 40% 尾部（通常含结论、报错堆栈）
    const headSize = Math.floor(maxChars * 0.6);
    const tailSize = maxChars - headSize;
    return {
      ...part,
      output: textToolResultOutput(
        `${text.slice(0, headSize)}\n\n[truncated: ${text.length} → ${maxChars} chars]\n\n${text.slice(-tailSize)}`,
      ),
    };
  });

  if (truncated > 0) {
    messages[lastIdx] = { ...last, content: newContent };
  }
  return truncated;
}

/**
 * 阶梯式上下文生命周期守卫（Cache-Friendly Watermark Guard）：
 * 解决“上下文瘦身”与“KV Cache 前缀命中率”之间的冲突：
 * - 低水位（< 60%）：零历史改写，100% 保持前缀与历史消息缓存命中；
 * - 软水位（>= 60%）：一次性执行 TTL 修剪 + Microcompact 释放旧工具大输出；
 * - 硬水位（>= 75%）：执行工具对边界对齐的 LLM 结构化摘要，并生成可落盘断点。
 */
export class ContextGuard {
  private readonly config: ContextGuardConfig;
  private readonly tokenTracker = new TokenTracker();
  private lastSummary: string;

  constructor(config?: Partial<ContextGuardConfig>, initialSummary = '') {
    this.config = { ...DEFAULT_GUARD_CONFIG, ...config };
    this.lastSummary = initialSummary;
  }

  getSummary(): string {
    return this.lastSummary;
  }

  getConfig(): ContextGuardConfig {
    return this.config;
  }

  /**
   * 仅执行零模型成本的本地瘦身（原地修改 messages）：
   * 尾部单条超大结果截断 + TTL 修剪 + Microcompact，适用于调试命令或主动释放旧工具输出。
   */
  pruneLocal(params: {
    messages: ModelMessage[];
    system?: string;
    timestamps?: Map<number, number>;
  }): ContextGuardReport {
    const { messages, system = '', timestamps } = params;
    const beforeTokens = estimatePromptTokens(system, messages);
    const singleTruncated = capRecentOversizedToolResult(
      messages,
      this.config.maxSingleToolResultChars,
    );
    const { ttlPruned, microCleared } = this.applyLocalPruneInPlace(messages, timestamps);
    const afterTokens = estimatePromptTokens(system, messages);

    return {
      action: ttlPruned > 0 || microCleared > 0 ? 'microcompacted' : 'none',
      beforeTokens,
      afterTokens,
      singleTruncated,
      microCleared,
      ttlPruned,
      compressedCount: 0,
    };
  }

  /**
   * 强制执行一次完整的两段式压缩（原地修改 messages，同步更新内部摘要、timestamps 与 TokenTracker）：
   * 供 `/compact` 等显式压缩指令调用，无视水位阈值。
   */
  async forceCompact(params: {
    model: any;
    messages: ModelMessage[];
    system?: string;
    timestamps?: Map<number, number>;
    keepRecentMessages?: number;
    signal?: AbortSignal;
  }): Promise<ContextGuardReport> {
    const {
      model,
      messages,
      system = '',
      timestamps,
      keepRecentMessages = this.config.keepRecentMessages,
      signal,
    } = params;

    const beforeTokens = estimatePromptTokens(system, messages);
    const singleTruncated = capRecentOversizedToolResult(
      messages,
      this.config.maxSingleToolResultChars,
    );
    const { ttlPruned, microCleared } = this.applyLocalPruneInPlace(messages, timestamps);

    return this.applySummarizeInPlace({
      model,
      messages,
      system,
      timestamps,
      keepRecentMessages,
      signal,
      beforeTokens,
      singleTruncated,
      microCleared,
      ttlPruned,
    });
  }

  async beforeStep(params: {
    model: any;
    messages: ModelMessage[];
    system: string;
    timestamps?: Map<number, number>;
    signal?: AbortSignal;
  }): Promise<ContextGuardReport> {
    const { model, messages, system, timestamps, signal } = params;

    // Stage 0: 仅限最新尾部单条超大结果兜底截断（不影响历史前缀缓存）
    const singleTruncated = capRecentOversizedToolResult(
      messages,
      this.config.maxSingleToolResultChars,
    );

    // 用“API 精确基准 + 增量估算”与“纯字符估算”中的较大值作为当前水位，宁可保守触发也不冒爆窗风险
    const heuristicTokens = estimatePromptTokens(system, messages);
    const beforeTokens = Math.max(this.tokenTracker.estimatedTokens, heuristicTokens);

    const softLimit = Math.floor(this.config.windowTokens * this.config.microcompactRatio);
    const hardLimit = Math.floor(this.config.windowTokens * this.config.summarizeRatio);

    // 【低水位 < 60%】严禁触碰历史消息，最大化 KV Cache 命中率
    if (beforeTokens < softLimit) {
      return {
        action: 'none',
        beforeTokens,
        afterTokens: beforeTokens,
        singleTruncated,
        microCleared: 0,
        ttlPruned: 0,
        compressedCount: 0,
      };
    }

    // 【软水位 >= 60%】先执行零模型成本的本地瘦身：TTL 修剪 + Microcompact（仅替换旧工具大输出）
    const { ttlPruned, microCleared } = this.applyLocalPruneInPlace(messages, timestamps);
    const afterMicroTokens = estimatePromptTokens(system, messages);

    // 若软水位清理后已低于硬水位，无需额外花钱调用 LLM 做摘要
    if (afterMicroTokens < hardLimit) {
      return {
        action: ttlPruned > 0 || microCleared > 0 ? 'microcompacted' : 'none',
        beforeTokens,
        afterTokens: afterMicroTokens,
        singleTruncated,
        microCleared,
        ttlPruned,
        compressedCount: 0,
      };
    }

    // 【硬水位 >= 75%】调用 LLM 将早期对话折叠为结构化摘要；tokenThreshold 传 0 是因为外层已做过水位判断
    return this.applySummarizeInPlace({
      model,
      messages,
      system,
      timestamps,
      keepRecentMessages: this.config.keepRecentMessages,
      signal,
      beforeTokens,
      singleTruncated,
      microCleared,
      ttlPruned,
    });
  }

  private applyLocalPruneInPlace(
    messages: ModelMessage[],
    timestamps?: Map<number, number>,
  ): { ttlPruned: number; microCleared: number } {
    let working = messages;
    let ttlPruned = 0;

    if (this.config.enableTtlPrune && timestamps && timestamps.size > 0) {
      const pruned = ttlPrune(working, timestamps);
      working = pruned.messages;
      ttlPruned = pruned.softPruned + pruned.hardPruned;
    }

    const micro = microcompact(working, this.config.keepRecentToolResults);
    working = micro.messages;

    if (ttlPruned > 0 || micro.cleared > 0) {
      this.tokenTracker.replaceMessages(messages, working);
      // 原地修改 messages 引用，确保外层 agentLoop 和 SessionManager 持有同一份数组
      messages.splice(0, messages.length, ...working);
    }

    return { ttlPruned, microCleared: micro.cleared };
  }

  private async applySummarizeInPlace(params: {
    model: any;
    messages: ModelMessage[];
    system: string;
    timestamps?: Map<number, number>;
    keepRecentMessages: number;
    signal?: AbortSignal;
    beforeTokens: number;
    singleTruncated: number;
    microCleared: number;
    ttlPruned: number;
  }): Promise<ContextGuardReport> {
    const {
      model,
      messages,
      system,
      timestamps,
      keepRecentMessages,
      signal,
      beforeTokens,
      singleTruncated,
      microCleared,
      ttlPruned,
    } = params;

    const comp = await summarize(model, messages, {
      existingSummary: this.lastSummary || undefined,
      tokenThreshold: 0,
      keepRecentMessages,
      signal,
    });

    if (comp.compressedCount > 0) {
      this.lastSummary = comp.summary;
      const oldLen = messages.length;
      const keptCount = oldLen - comp.compressedCount;
      // prefixCount = 新增的摘要消息（以及可能补入的 assistant 桥接消息）条数
      const prefixCount = comp.messages.length - keptCount;

      // 摘要折叠改变了消息数组下标，必须同步重映射 timestamps，避免后续 TTL 修剪错位
      if (timestamps) {
        const nextTimestamps = new Map<number, number>();
        const now = Date.now();
        for (let i = 0; i < prefixCount; i++) {
          nextTimestamps.set(i, now);
        }
        for (let i = 0; i < keptCount; i++) {
          const prevTs = timestamps.get(comp.compressedCount + i) ?? now;
          nextTimestamps.set(prefixCount + i, prevTs);
        }
        timestamps.clear();
        for (const [k, v] of nextTimestamps) timestamps.set(k, v);
      }

      messages.splice(0, messages.length, ...comp.messages);
      const afterSumTokens = estimatePromptTokens(system, messages);
      // 摘要后历史已彻底重构，用估算值重置 TokenTracker 基准
      this.tokenTracker.updateFromAPI(afterSumTokens);

      return {
        action: 'summarized',
        beforeTokens,
        afterTokens: afterSumTokens,
        singleTruncated,
        microCleared,
        ttlPruned,
        compressedCount: comp.compressedCount,
        summary: comp.summary,
        keptMessages: [...messages],
      };
    }

    return {
      action: ttlPruned > 0 || microCleared > 0 ? 'microcompacted' : 'none',
      beforeTokens,
      afterTokens: estimatePromptTokens(system, messages),
      singleTruncated,
      microCleared,
      ttlPruned,
      compressedCount: 0,
    };
  }

  /**
   * 每步模型调用完成后，用 API 返回的真实输入 Token 总数（含缓存命中/写入）校准 TokenTracker，
   * 再把本步新追加的 assistant/tool 消息计入待估算增量。
   */
  afterStep(usage: StepUsage, appendedMessages: ModelMessage[]): void {
    const promptTotal =
      usage.inputTokens + usage.cacheReadTokens + usage.cacheWriteTokens;
    if (promptTotal > 0) {
      this.tokenTracker.updateFromAPI(promptTotal);
      this.tokenTracker.addMessages(appendedMessages);
    }
  }
}
