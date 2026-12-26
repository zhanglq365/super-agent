// --- 错误分类 ---

function extractHttpStatus(error: Error): number | undefined {
  const errObj = error as any;
  const direct =
    errObj.statusCode ??
    errObj.status ??
    errObj.response?.status ??
    errObj.cause?.statusCode ??
    errObj.cause?.status;
  if (typeof direct === 'number' && direct >= 100 && direct <= 599) {
    return direct;
  }

  const message = error.message || '';
  // 匹配明确的 HTTP 状态码上下文或消息开头的 4xx/5xx，避免误匹配普通业务数字（如 "400 tokens"）
  const explicitMatch =
    message.match(/\b(?:HTTP|status(?:\s*code)?|code)\s*[:=]?\s*([1-5]\d{2})\b/i) ??
    message.match(/^\s*([45]\d{2})\b/);
  if (explicitMatch) {
    return parseInt(explicitMatch[1], 10);
  }
  return undefined;
}

export function isRetryable(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  if (error.name === 'AbortError') return false;
  if (error.name === 'TimeoutError') return true;

  const status = extractHttpStatus(error);
  if (status !== undefined) {
    if ([429, 529, 408].includes(status)) return true;
    if (status >= 500 && status < 600) return true;
    if (status >= 400 && status < 500) return false;
  }

  const message = error.message || '';
  // 网络错误与超时
  if (message.includes('ECONNRESET') || message.includes('EPIPE')) return true;
  if (message.includes('ETIMEDOUT') || /timeout/i.test(message)) return true;
  if (message.includes('fetch failed') || /network/i.test(message)) return true;
  // AI SDK 会把流式错误包装成 NoOutputGeneratedError
  if (message.includes('No output generated')) return true;

  return false;
}

// --- 指数退避 + 随机抖动 ---

export function calculateDelay(attempt: number, baseMs = 500, maxMs = 30000): number {
  const exponential = baseMs * Math.pow(2, attempt - 1);
  const capped = Math.min(exponential, maxMs);
  const jitterRange = capped * 0.25;
  // 加随机抖动，将重试请求分散到不同时间点，避免惊群效应
  const jittered = capped + (Math.random() * 2 - 1) * jitterRange;
  return Math.max(0, Math.round(jittered));
}

/** 支持 AbortSignal 的异步等待：取消时立即清理定时器并抛出 AbortError */
export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Aborted', 'AbortError'));
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);

    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };

    signal?.addEventListener('abort', onAbort, { once: true });
  });
}
