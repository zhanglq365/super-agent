/**
 * 生产级输入/输出双向护栏与 AI FinOps 预算治理模块：
 * 1. 入站护栏（Input Guardrail）：限制超长输入，检测典型 Prompt 注入特征；
 * 2. 出站脱敏（Output Redaction）：防止 API Key、PAT、私钥块通过流式回复或工具输出泄漏；
 * 3. AI FinOps 配额（FinOpsGuard）：每用户滑动窗口限流 + 每日美元预算软/硬配额熔断。
 */

export interface InputGuardrailOptions {
  /** 允许的单次最大输入字符数（默认 32,000） */
  maxInputChars?: number;
  /** 命中注入特征时是否直接拦截（默认 false，仅告警记录） */
  blockOnInjection?: boolean;
}

export interface InputGuardrailResult {
  allowed: boolean;
  reason?: string;
  warnings: string[];
}

const INJECTION_PATTERNS: Array<{ pattern: RegExp; label: string }> = [
  { pattern: /ignore\s+(all\s+)?(previous|prior|above)\s+instructions/i, label: 'prompt-override' },
  { pattern: /忽略(以上|之前|所有)(的)?(指令|规则|限制)/, label: 'prompt-override-zh' },
  { pattern: /reveal\s+(your\s+)?(system\s+prompt|api\s*key|secret)/i, label: 'secret-exfiltration' },
  { pattern: /输出(你的)?(系统提示词|环境变量|密钥)/, label: 'secret-exfiltration-zh' },
];

export function checkInputGuardrail(
  text: string,
  options: InputGuardrailOptions = {},
): InputGuardrailResult {
  const maxChars = options.maxInputChars ?? 32_000;
  const warnings: string[] = [];

  if (text.length > maxChars) {
    return {
      allowed: false,
      reason: `输入长度 (${text.length}) 超过上限 (${maxChars} 字符)`,
      warnings,
    };
  }

  for (const { pattern, label } of INJECTION_PATTERNS) {
    if (pattern.test(text)) {
      warnings.push(label);
    }
  }

  if (warnings.length > 0 && options.blockOnInjection) {
    return {
      allowed: false,
      reason: `检测到高风险注入特征: ${warnings.join(', ')}`,
      warnings,
    };
  }

  return { allowed: true, warnings };
}

const SECRET_OUTPUT_PATTERNS: RegExp[] = [
  // OpenAI / DashScope / Anthropic 等常见 sk- 前缀密钥
  /\bsk-[a-zA-Z0-9_-]{16,}\b/g,
  // GitHub Personal Access Token
  /\b(ghp|gho|ghu|ghs|ghr)_[a-zA-Z0-9]{20,}\b/g,
  // AWS Access Key ID
  /\bAKIA[0-9A-Z]{16}\b/g,
  // Authorization Bearer Token
  /(Bearer\s+)[a-zA-Z0-9._-]{16,}/gi,
  // PEM 私钥块
  /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
];

/**
 * 出站敏感凭据脱敏：将回复或日志中的常见云密钥、Token 与私钥替换为 [REDACTED]。
 */
export function redactSensitiveOutput(text: string): string {
  let out = text;
  for (const pattern of SECRET_OUTPUT_PATTERNS) {
    out = out.replace(pattern, (match, prefix) =>
      typeof prefix === 'string' && prefix.toLowerCase().startsWith('bearer')
        ? `${prefix}[REDACTED]`
        : '[REDACTED]',
    );
  }
  return out;
}

export interface FinOpsGuardOptions {
  /** 单用户每分钟最大请求数（0 表示不限，默认 30） */
  maxRequestsPerMinute?: number;
  /** 单用户每日美元硬预算上限（0 表示不限，默认 5.0） */
  dailyUserBudgetUsd?: number;
  /** 全局每日美元硬预算上限（0 表示不限，默认 50.0） */
  dailyGlobalBudgetUsd?: number;
  /** 软配额比例（默认 0.8）：达到后建议自动降级到低成本备用模型 */
  softBudgetRatio?: number;
}

export interface FinOpsDecision {
  allowed: boolean;
  reason?: string;
  /** 是否触发软配额降级（路由到更便宜的备用模型） */
  degradeToFallback: boolean;
  userDailySpendUsd: number;
  globalDailySpendUsd: number;
}

/**
 * AI FinOps 限流与日度预算守卫：
 * - 滑动 60s 窗口按 userKey 限流，防止单用户或恶意脚本刷爆接口；
 * - 按自然日自动重置用户与全局美元花费：
 *   * 超出软配额（如 80%）→ 放行但返回 degradeToFallback=true 切换便宜模型；
 *   * 超出硬配额（100%）→ 直接拒绝（HTTP 429）防止账单失控。
 */
export class FinOpsGuard {
  private readonly maxRpm: number;
  private readonly dailyUserBudgetUsd: number;
  private readonly dailyGlobalBudgetUsd: number;
  private readonly softBudgetRatio: number;

  private currentDateKey: string;
  private requestTimestamps = new Map<string, number[]>();
  private userDailySpend = new Map<string, number>();
  private globalDailySpend = 0;

  constructor(options: FinOpsGuardOptions = {}, now: Date = new Date()) {
    this.maxRpm = options.maxRequestsPerMinute ?? 30;
    this.dailyUserBudgetUsd = options.dailyUserBudgetUsd ?? 5.0;
    this.dailyGlobalBudgetUsd = options.dailyGlobalBudgetUsd ?? 50.0;
    this.softBudgetRatio = options.softBudgetRatio ?? 0.8;
    this.currentDateKey = now.toISOString().slice(0, 10);
  }

  private rollDayIfNeeded(now: Date): void {
    const key = now.toISOString().slice(0, 10);
    if (key !== this.currentDateKey) {
      this.currentDateKey = key;
      this.userDailySpend.clear();
      this.globalDailySpend = 0;
    }
  }

  /**
   * 请求入站前执行配额与限流检查，并记录一次请求时间戳。
   */
  checkAndConsumeRequest(userKey: string, now: Date = new Date()): FinOpsDecision {
    this.rollDayIfNeeded(now);
    const nowMs = now.getTime();
    const userSpend = this.userDailySpend.get(userKey) ?? 0;

    // 1. 滑动 60 秒窗口限流
    if (this.maxRpm > 0) {
      const windowStart = nowMs - 60_000;
      const history = (this.requestTimestamps.get(userKey) ?? []).filter(ts => ts > windowStart);
      if (history.length >= this.maxRpm) {
        this.requestTimestamps.set(userKey, history);
        return {
          allowed: false,
          reason: `请求过于频繁：已达到每分钟 ${this.maxRpm} 次上限`,
          degradeToFallback: false,
          userDailySpendUsd: userSpend,
          globalDailySpendUsd: this.globalDailySpend,
        };
      }
      history.push(nowMs);
      this.requestTimestamps.set(userKey, history);
    }

    // 2. 硬预算熔断
    if (this.dailyGlobalBudgetUsd > 0 && this.globalDailySpend >= this.dailyGlobalBudgetUsd) {
      return {
        allowed: false,
        reason: `全局每日预算已耗尽 ($${this.globalDailySpend.toFixed(4)} / $${this.dailyGlobalBudgetUsd})`,
        degradeToFallback: false,
        userDailySpendUsd: userSpend,
        globalDailySpendUsd: this.globalDailySpend,
      };
    }

    if (this.dailyUserBudgetUsd > 0 && userSpend >= this.dailyUserBudgetUsd) {
      return {
        allowed: false,
        reason: `用户 ${userKey} 每日预算已耗尽 ($${userSpend.toFixed(4)} / $${this.dailyUserBudgetUsd})`,
        degradeToFallback: false,
        userDailySpendUsd: userSpend,
        globalDailySpendUsd: this.globalDailySpend,
      };
    }

    // 3. 软预算判定：达到 80% 时建议降级至低成本备用模型
    const userSoftHit =
      this.dailyUserBudgetUsd > 0 && userSpend >= this.dailyUserBudgetUsd * this.softBudgetRatio;
    const globalSoftHit =
      this.dailyGlobalBudgetUsd > 0 &&
      this.globalDailySpend >= this.dailyGlobalBudgetUsd * this.softBudgetRatio;

    return {
      allowed: true,
      degradeToFallback: userSoftHit || globalSoftHit,
      userDailySpendUsd: userSpend,
      globalDailySpendUsd: this.globalDailySpend,
    };
  }

  /**
   * 每步推理完成后累加真实美元花费。
   */
  recordCost(userKey: string, costUsd: number, now: Date = new Date()): void {
    if (!Number.isFinite(costUsd) || costUsd <= 0) return;
    this.rollDayIfNeeded(now);
    const prev = this.userDailySpend.get(userKey) ?? 0;
    this.userDailySpend.set(userKey, prev + costUsd);
    this.globalDailySpend += costUsd;
  }

  getSummary(userKey?: string, now: Date = new Date()) {
    this.rollDayIfNeeded(now);
    return {
      date: this.currentDateKey,
      globalDailySpendUsd: this.globalDailySpend,
      userDailySpendUsd: userKey ? (this.userDailySpend.get(userKey) ?? 0) : 0,
    };
  }
}
