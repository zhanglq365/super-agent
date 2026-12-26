import type { Interface as ReadlineInterface } from 'node:readline';

export type ApprovalDecision = 'allow-once' | 'allow-session' | 'deny';

export interface ApprovalRequest {
  toolName: string;
  input: unknown;
  reason: string;
  sessionId?: string;
}

export interface ApprovalResponse {
  decision: ApprovalDecision;
  reason?: string;
}

export type ApprovalProvider = (
  request: ApprovalRequest,
  signal?: AbortSignal,
) => Promise<ApprovalResponse | ApprovalDecision>;

export const DEFAULT_APPROVAL_TIMEOUT_MS = 60_000;

function normalizeResponse(res: ApprovalResponse | ApprovalDecision): ApprovalResponse {
  if (typeof res === 'string') return { decision: res };
  return res;
}

/**
 * 带超时与 AbortSignal 保护的审批调用（Fail-Closed）：
 * 无论超时、取消还是审批器抛异常，均默认返回 deny，确保高危操作不会因异常被放行。
 */
export async function requestApprovalWithTimeout(
  provider: ApprovalProvider,
  request: ApprovalRequest,
  options: { timeoutMs?: number; signal?: AbortSignal } = {},
): Promise<ApprovalResponse> {
  const { timeoutMs = DEFAULT_APPROVAL_TIMEOUT_MS, signal } = options;

  if (signal?.aborted) {
    return { decision: 'deny', reason: '操作已被取消' };
  }

  const ac = new AbortController();
  const combinedSignal = signal
    ? AbortSignal.any([signal, ac.signal])
    : ac.signal;

  return new Promise<ApprovalResponse>((resolve) => {
    let settled = false;
    const finish = (response: ApprovalResponse) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (signal) signal.removeEventListener('abort', onAbort);
      resolve(response);
    };

    const onAbort = () => {
      ac.abort();
      finish({ decision: 'deny', reason: '操作已被外部中断' });
    };

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    const timer = setTimeout(() => {
      ac.abort();
      finish({ decision: 'deny', reason: `审批超时 (${timeoutMs}ms)，已自动拒绝` });
    }, timeoutMs);

    Promise.resolve()
      .then(() => provider(request, combinedSignal))
      .then(res => finish(normalizeResponse(res)))
      .catch(err => {
        const msg = err instanceof Error ? err.message : String(err);
        finish({ decision: 'deny', reason: `审批异常: ${msg}` });
      });
  });
}

/**
 * CLI 交互式审批器：
 * 暂停当前工具执行，在终端提示用户选择 y（允许一次）/ a（本会话始终允许）/ N（拒绝）。
 */
export function createCliApprovalProvider(rl: ReadlineInterface): ApprovalProvider {
  return (request, signal) => {
    return new Promise<ApprovalResponse>((resolve) => {
      const preview = JSON.stringify(request.input);
      const compactPreview = preview.length > 180 ? preview.slice(0, 180) + '...' : preview;
      console.log(`\n  [人工审批] 工具: ${request.toolName}`);
      console.log(`  [人工审批] 原因: ${request.reason}`);
      console.log(`  [人工审批] 参数: ${compactPreview}`);

      const onAbort = () => {
        resolve({ decision: 'deny', reason: '审批已超时或被取消' });
      };
      signal?.addEventListener('abort', onAbort, { once: true });

      rl.question('  是否允许执行？(y=允许一次 / a=本会话始终允许 / N=拒绝): ', (answer) => {
        signal?.removeEventListener('abort', onAbort);
        const norm = answer.trim().toLowerCase();
        if (norm === 'y' || norm === 'yes') {
          resolve({ decision: 'allow-once' });
        } else if (norm === 'a' || norm === 'always') {
          resolve({ decision: 'allow-session' });
        } else {
          resolve({ decision: 'deny', reason: '用户拒绝执行' });
        }
      });
    });
  };
}
