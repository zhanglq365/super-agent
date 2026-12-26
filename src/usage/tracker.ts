import { mkdirSync } from 'node:fs';
import { appendFile } from 'node:fs/promises';
import { dirname } from 'node:path';

/**
 * 各家模型的 prompt cache 计费规则（单位：$ / 1M tokens，2026-05 数据）。
 *
 * 命中折扣不是行业默认 10x，每家差异不小：
 * - Claude：cache read = 10% input；write 5min = 125%、1h = 200%
 * - OpenAI：自动缓存，命中折扣按模型分档（4o 系列 50%，GPT-5 / 4.1 系列 25%）
 * - Gemini：cache read = 10% input（explicit 模式按存储时长另收费，这里没列）
 * - DeepSeek：cache hit = 10% miss，没有写入费、没有 TTL 概念
 * - Qwen：implicit 20%、explicit 10%（字段跟 Anthropic 一样是 `cache_control: ephemeral`）
 * - Kimi：自动模式 25%
 * - Doubao：显式 cache，命中价 = 40% miss
 *
 * 加新模型直接扩这张表就行。
 */
export interface ModelPricing {
  input: number;       // $ / 1M input tokens (cache miss)
  output: number;      // $ / 1M output tokens
  cacheWrite: number;  // $ / 1M tokens written to cache
  cacheRead: number;   // $ / 1M tokens read from cache (hit)
}

export const PRICE_TABLE: Record<string, ModelPricing> = {
  // Anthropic（最新主力，2026 上半年发布的 4.7 系列）
  'claude-opus-4-7': { input: 15.00, output: 75.00, cacheWrite: 18.75, cacheRead: 1.50 },
  'claude-sonnet-4-7': { input: 3.00, output: 15.00, cacheWrite: 3.75, cacheRead: 0.30 },
  'claude-haiku-4-5': { input: 1.00, output: 5.00, cacheWrite: 1.25, cacheRead: 0.10 },
  // OpenAI（GPT-5 系列；GPT-5.5 默认 24h extended cache）
  'gpt-5-5': { input: 5.00, output: 20.00, cacheWrite: 5.00, cacheRead: 0.50 },
  'gpt-5': { input: 5.00, output: 15.00, cacheWrite: 5.00, cacheRead: 1.25 },
  // Google（Gemini 3 系列，最新 preview）
  'gemini-3-pro': { input: 2.50, output: 12.00, cacheWrite: 2.50, cacheRead: 0.625 },
  'gemini-3-flash': { input: 0.30, output: 1.20, cacheWrite: 0.30, cacheRead: 0.075 },
  // 国产
  'deepseek-v3-2': { input: 0.27, output: 1.10, cacheWrite: 0.27, cacheRead: 0.027 },
  'qwen-plus-latest': { input: 0.40, output: 1.20, cacheWrite: 0.40, cacheRead: 0.08 },
  'qwen-turbo-latest': { input: 0.05, output: 0.20, cacheWrite: 0.05, cacheRead: 0.01 },
  'qwen3-6-plus': { input: 0.40, output: 1.20, cacheWrite: 0.40, cacheRead: 0.04 },
  'kimi-k2-6': { input: 0.60, output: 2.50, cacheWrite: 0.60, cacheRead: 0.15 },
  'doubao-2-0-pro': { input: 0.30, output: 0.90, cacheWrite: 0.30, cacheRead: 0.12 },
  // 课程内 mock，用 Haiku 4.5 同档价格
  'mock-model': { input: 1.00, output: 5.00, cacheWrite: 1.25, cacheRead: 0.10 },
};

export interface StepUsage {
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheWriteTokens: number;
}

export interface StepRecord extends StepUsage {
  ts: number;
  model: string;
  cost: number;
}

const DEFAULT_MAX_IN_MEMORY_STEPS = 2_000;

export class UsageTracker {
  private steps: StepRecord[] = [];
  private logPathTemplate?: string;
  private writeChain: Promise<void> = Promise.resolve();
  private readonly maxInMemorySteps: number;

  // 累计统计独立于滑动窗口 steps[]，即使裁剪旧明细后 totals() 仍保持准确
  private totalSteps = 0;
  private totalInputTokens = 0;
  private totalOutputTokens = 0;
  private totalCacheReadTokens = 0;
  private totalCacheWriteTokens = 0;
  private totalCost = 0;
  private totalBaselineCost = 0;

  constructor(logPath?: string, maxInMemorySteps = DEFAULT_MAX_IN_MEMORY_STEPS) {
    this.logPathTemplate = logPath;
    this.maxInMemorySteps = Math.max(1, maxInMemorySteps);
    if (logPath) mkdirSync(dirname(this.resolveLogPath()), { recursive: true });
  }

  /**
   * 支持按日期自动轮转用量日志文件：
   * - 若路径含 `{date}` 占位符，自动替换为当天 `YYYY-MM-DD`；
   * - 若路径以 `today.jsonl` 结尾，兼容旧配置同时自动按天切分为 `YYYY-MM-DD.jsonl`；
   * - 其余自定义固定路径原样保留。
   */
  resolveLogPath(now: Date = new Date()): string {
    if (!this.logPathTemplate) return '';
    const dateStr = now.toISOString().slice(0, 10);
    if (this.logPathTemplate.includes('{date}')) {
      return this.logPathTemplate.replaceAll('{date}', dateStr);
    }
    if (this.logPathTemplate.endsWith('today.jsonl')) {
      return this.logPathTemplate.replace(/today\.jsonl$/, `${dateStr}.jsonl`);
    }
    return this.logPathTemplate;
  }

  record(model: string, usage: StepUsage): StepRecord {
    const cost = computeCost(model, usage);
    const now = new Date();
    const record: StepRecord = { ts: now.getTime(), model, cost, ...usage };
    this.steps.push(record);
    if (this.steps.length > this.maxInMemorySteps) {
      this.steps.splice(0, this.steps.length - this.maxInMemorySteps);
    }

    const p = PRICE_TABLE[model] || PRICE_TABLE['mock-model'];
    const inputLike = usage.inputTokens + usage.cacheReadTokens + usage.cacheWriteTokens;
    this.totalSteps += 1;
    this.totalInputTokens += usage.inputTokens;
    this.totalOutputTokens += usage.outputTokens;
    this.totalCacheReadTokens += usage.cacheReadTokens;
    this.totalCacheWriteTokens += usage.cacheWriteTokens;
    this.totalCost += cost;
    this.totalBaselineCost += (inputLike * p.input + usage.outputTokens * p.output) / 1_000_000;

    if (this.logPathTemplate) {
      const targetPath = this.resolveLogPath(now);
      // 串行异步追加写入：不阻塞事件循环，同时保证 JSONL 行序严格完整不交错
      this.writeChain = this.writeChain
        .then(async () => {
          mkdirSync(dirname(targetPath), { recursive: true });
          await appendFile(targetPath, JSON.stringify(record) + '\n', 'utf-8');
        })
        .catch(() => { /* 记账落盘失败不影响主对话链路 */ });
    }
    return record;
  }

  /** 等待所有在途异步用量日志刷盘完成（用于优雅停机） */
  async flush(): Promise<void> {
    await this.writeChain;
  }

  totals() {
    const totalInputLike =
      this.totalInputTokens + this.totalCacheReadTokens + this.totalCacheWriteTokens;
    const hitRate = totalInputLike > 0 ? this.totalCacheReadTokens / totalInputLike : 0;
    return {
      inputTokens: this.totalInputTokens,
      outputTokens: this.totalOutputTokens,
      cacheReadTokens: this.totalCacheReadTokens,
      cacheWriteTokens: this.totalCacheWriteTokens,
      cost: this.totalCost,
      hitRate,
      baselineCost: this.totalBaselineCost,
      savedCost: this.totalBaselineCost - this.totalCost,
      steps: this.totalSteps,
    };
  }

  get inMemoryStepCount(): number {
    return this.steps.length;
  }

  recent(n: number): StepRecord[] {
    return this.steps.slice(-n);
  }
}

export function computeCost(model: string, usage: StepUsage): number {
  const p = PRICE_TABLE[model] || PRICE_TABLE['mock-model'];
  return (
    (usage.inputTokens * p.input
      + usage.outputTokens * p.output
      + usage.cacheReadTokens * p.cacheRead
      + usage.cacheWriteTokens * p.cacheWrite)
    / 1_000_000
  );
}

/**
 * 把 AI SDK 返回的 usage 对象规范化成四类 token（非缓存输入、输出、缓存命中、缓存写入）。
 *
 * 同时兼容：
 * - AI SDK v7 标准结构：`usage.inputTokenDetails.{noCacheTokens, cacheReadTokens, cacheWriteTokens}`
 * - AI SDK v5 / Provider 兼容字段：`cachedInputTokens`、`cacheCreationInputTokens`、`providerMetadata`
 */
export function normalizeUsage(usage: any): StepUsage {
  if (!usage) return { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0 };

  const details = usage.inputTokenDetails;

  const cacheRead =
    details?.cacheReadTokens
    ?? usage.cachedInputTokens
    ?? usage.providerMetadata?.openai?.cachedTokens
    ?? 0;

  const cacheWrite =
    details?.cacheWriteTokens
    ?? usage.cacheCreationInputTokens
    ?? usage.providerMetadata?.anthropic?.cacheCreationInputTokens
    ?? 0;

  let inputTokens: number;
  if (typeof details?.noCacheTokens === 'number') {
    inputTokens = details.noCacheTokens;
  } else {
    inputTokens = usage.inputTokens ?? 0;
    if (cacheRead && inputTokens >= cacheRead) inputTokens -= cacheRead;
    if (details && cacheWrite && inputTokens >= cacheWrite) inputTokens -= cacheWrite;
  }

  return {
    inputTokens: Math.max(0, inputTokens),
    outputTokens: usage.outputTokens ?? 0,
    cacheReadTokens: cacheRead,
    cacheWriteTokens: cacheWrite,
  };
}
