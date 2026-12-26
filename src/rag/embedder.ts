const DIMS = 128;
const DEFAULT_BATCH_SIZE = 10; // DashScope text-embedding-v3 单次请求最多 10 条文本
const DEFAULT_MAX_RETRIES = 3;
const DEFAULT_EMBED_TIMEOUT_MS = 15_000;
const MAX_CACHE_ENTRIES = 5000;

export type EmbeddingFn = (texts: string[]) => Promise<number[][]>;

export interface DashScopeEmbedderOptions {
  model?: string;
  dimensions?: number;
  batchSize?: number;
  maxRetries?: number;
  baseDelayMs?: number;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

export interface EmbedOptions {
  /** 单次向底层 EmbeddingFn 发送的最大文本条数，默认 10 */
  batchSize?: number;
  /** 遇到临时网络/429/5xx 错误时的最大重试次数，默认 3 */
  maxRetries?: number;
  /** 退避基础延迟毫秒数，默认 300 */
  baseDelayMs?: number;
  /** 缓存命名空间（区分不同模型/维度，避免跨配置串缓存） */
  cacheKeyPrefix?: string;
}

function isRetryableEmbedError(err: unknown): boolean {
  if (err instanceof Error && err.name === 'TimeoutError') return true;
  const msg = err instanceof Error ? err.message : String(err);
  return /\b(429|500|502|503|504)\b|ECONNRESET|ETIMEDOUT|timeout|fetch failed|network/i.test(msg);
}

function sleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms));
}

/**
 * 本地离线确定性 Mock Embedder（支持自定义维度）：
 * 使用字符级 bigram + unigram 哈希投影并做 L2 归一化，
 * 使语义/词汇相近的文本在余弦相似度上明显高于完全无关的文本，便于离线测试。
 */
export function createMockEmbedder(dimensions: number = DIMS): EmbeddingFn {
  return async (texts: string[]) => texts.map(t => mockEmbed(t, dimensions));
}

/**
 * 生产级 DashScope Embedding 客户端：
 * - 支持自定义维度（如 128 / 512 / 1024）与模型名；
 * - 自动按 batchSize（默认 10）分批发送，避免触发 DashScope 单次 10 条上限 400 错误；
 * - 内置指数退避重试，扛住 429 限流与短时网关抖动。
 */
export function createDashScopeEmbedder(
  apiKey: string,
  options: DashScopeEmbedderOptions = {},
): EmbeddingFn {
  const model = options.model ?? 'text-embedding-v3';
  const dimensions = options.dimensions ?? DIMS;
  const batchSize = Math.max(1, options.batchSize ?? DEFAULT_BATCH_SIZE);
  const maxRetries = Math.max(0, options.maxRetries ?? DEFAULT_MAX_RETRIES);
  const baseDelayMs = options.baseDelayMs ?? 300;
  const timeoutMs = options.timeoutMs ?? DEFAULT_EMBED_TIMEOUT_MS;
  const fetchFn = options.fetchImpl ?? fetch;

  return async (texts: string[]) => {
    const allVectors: number[][] = [];

    for (let start = 0; start < texts.length; start += batchSize) {
      const batch = texts.slice(start, start + batchSize);
      const vectors = await withRetry(
        async () => {
          const resp = await fetchFn(
            'https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings',
            {
              method: 'POST',
              headers: {
                Authorization: `Bearer ${apiKey}`,
                'Content-Type': 'application/json',
              },
              signal: timeoutMs > 0 ? AbortSignal.timeout(timeoutMs) : undefined,
              body: JSON.stringify({
                model,
                input: batch,
                dimensions,
              }),
            },
          );
          if (!resp.ok) {
            throw new Error(`Embedding API error: ${resp.status} ${await resp.text()}`);
          }
          const data = (await resp.json()) as any;
          return data.data.map((d: any) => d.embedding as number[]);
        },
        maxRetries,
        baseDelayMs,
      );
      allVectors.push(...vectors);
    }

    return allVectors;
  };
}

async function withRetry<T>(
  task: () => Promise<T>,
  maxRetries: number,
  baseDelayMs: number,
): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await task();
    } catch (err) {
      if (attempt >= maxRetries || !isRetryableEmbedError(err)) {
        throw err;
      }
      const delay = baseDelayMs * Math.pow(2, attempt);
      await sleep(delay);
    }
  }
}

// 有界 LRU 缓存：防止长期运行的后端进程因缓存无限增长导致 OOM
const embedCache = new Map<string, number[]>();

function cacheSet(key: string, vec: number[]): void {
  if (embedCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = embedCache.keys().next().value;
    if (oldestKey !== undefined) embedCache.delete(oldestKey);
  }
  embedCache.set(key, vec);
}

/**
 * 统一向量化入口：
 * 1. 先命中进程内 LRU 缓存，避免重复计算相同文本；
 * 2. 对未命中文本自动按 batchSize 分批调用底层 fn 并支持指数退避重试。
 */
export async function embed(
  fn: EmbeddingFn,
  texts: string[],
  options: EmbedOptions = {},
): Promise<number[][]> {
  if (texts.length === 0) return [];

  const batchSize = Math.max(1, options.batchSize ?? DEFAULT_BATCH_SIZE);
  const maxRetries = Math.max(0, options.maxRetries ?? DEFAULT_MAX_RETRIES);
  const baseDelayMs = options.baseDelayMs ?? 300;
  const prefix = options.cacheKeyPrefix ?? '';

  const results: number[][] = new Array(texts.length);
  const uncached: Array<{ idx: number; text: string; key: string }> = [];

  for (let i = 0; i < texts.length; i++) {
    const key = prefix ? `${prefix}::${texts[i]}` : texts[i];
    const cached = embedCache.get(key);
    if (cached) {
      results[i] = cached;
    } else {
      uncached.push({ idx: i, text: texts[i], key });
    }
  }

  for (let start = 0; start < uncached.length; start += batchSize) {
    const slice = uncached.slice(start, start + batchSize);
    const vectors = await withRetry(
      () => fn(slice.map(u => u.text)),
      maxRetries,
      baseDelayMs,
    );
    for (let i = 0; i < slice.length; i++) {
      results[slice[i].idx] = vectors[i];
      cacheSet(slice[i].key, vectors[i]);
    }
  }

  return results;
}

export function clearEmbedCache(): void {
  embedCache.clear();
}

function mockEmbed(text: string, dims: number = DIMS): number[] {
  const vec = new Array<number>(dims).fill(0);
  const normalized = text.toLowerCase().trim();

  // 基于字符与二元组哈希投影，让包含相同词根/中文双字的文本向量更接近
  for (let i = 0; i < normalized.length; i++) {
    const c1 = normalized.charCodeAt(i);
    if (c1 <= 32) continue;
    const h1 = (c1 * 31 + 17) % dims;
    vec[h1] += 1;
    if (i + 1 < normalized.length) {
      const c2 = normalized.charCodeAt(i + 1);
      if (c2 > 32) {
        const h2 = (c1 * 131 + c2 * 17) % dims;
        vec[h2] += 2.5;
      }
    }
  }

  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) || 1;
  return vec.map(v => v / norm);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return dot / (Math.sqrt(normA) * Math.sqrt(normB) || 1);
}

export { DIMS };
