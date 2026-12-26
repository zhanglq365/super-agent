import { HookPipeline } from './hooks.js';
import { logger } from '../observability/logger.js';
import { canUseTool, type Role } from './roles.js';
import { classifyBashCommand } from './bash-classifier.js';
import {
  DEFAULT_APPROVAL_TIMEOUT_MS,
  requestApprovalWithTimeout,
  type ApprovalProvider,
} from './approval.js';

const PROTECTED_CONFIG_PATTERN =
  /(^|\/)(package\.json|tsconfig\.json|super-agent\.config\.json|Dockerfile|docker-compose\.ya?ml)$/i;

export interface ToolSecurityPolicyOptions {
  /** 是否对中危 bash 命令与关键配置文件修改强制要求人工审批（HITL） */
  requireApproval?: boolean;
  /** 是否对文件写入工具打印审计日志 */
  auditLog?: boolean;
  /** 是否在 bash 输出前附加 ISO 时间戳 */
  bashTimestamp?: boolean;
  /** 可选自定义 HookPipeline；不传则自动创建 */
  hookPipeline?: HookPipeline;
}

export interface ToolPreCheckContext {
  toolName: string;
  input: unknown;
  role: Role;
  sessionId?: string;
  signal?: AbortSignal;
  approvalProvider?: ApprovalProvider;
  approvalTimeoutMs?: number;
  sessionApprovedTools?: Set<string>;
}

export type ToolPreCheckResult =
  | { allowed: true; input: unknown }
  | { allowed: false; message: string };

/**
 * 工具安全裁决深模块：
 * 将 RBAC 权限校验、Bash 风险分级（单次判责）、关键配置文件保护、
 * Pre/Post Hook 管线与 Fail-Closed HITL 人工审批统一收口，
 * 避免安全规则散落在 ToolRegistry、Hook 与启动入口中造成重复判责或遗漏。
 */
export class ToolSecurityPolicy {
  private readonly requireApproval: boolean;
  private hookPipeline: HookPipeline;

  constructor(options: ToolSecurityPolicyOptions = {}) {
    this.requireApproval = options.requireApproval ?? false;
    this.hookPipeline = options.hookPipeline ?? new HookPipeline();

    if (options.auditLog) {
      this.hookPipeline.registerPre('audit-log', (toolName, input) => {
        if (toolName === 'write_file' || toolName === 'edit_file') {
          const target = (input as any)?.path || 'unknown';
          logger.info('security.file_write_audit', { toolName, path: target });
        }
        return { action: 'allow' };
      });
    }

    if (options.bashTimestamp) {
      this.hookPipeline.registerPost('bash-timestamp', (toolName, _input, output) => {
        if (toolName === 'bash') {
          const timestamp = new Date().toISOString();
          return {
            action: 'modify',
            modifiedOutput: `[${timestamp}]\n${output}`,
          };
        }
        return { action: 'allow' };
      });
    }
  }

  canUseTool(role: Role, toolName: string): boolean {
    return canUseTool(role, toolName);
  }

  setHookPipeline(pipeline: HookPipeline): void {
    this.hookPipeline = pipeline;
  }

  getHookPipeline(): HookPipeline {
    return this.hookPipeline;
  }

  async checkBeforeExecute(ctx: ToolPreCheckContext): Promise<ToolPreCheckResult> {
    const { toolName, role } = ctx;
    let currentInput = ctx.input;

    // 1. RBAC 兜底校验（防止绕过可见工具列表直接调用）
    if (!this.canUseTool(role, toolName)) {
      return {
        allowed: false,
        message: `[权限拒绝] 角色 ${role} 无权执行工具 ${toolName}`,
      };
    }

    let approvalReason: string | undefined;

    // 2. Bash 风险检测（唯一判责入口）
    if (toolName === 'bash' && typeof (currentInput as any)?.command === 'string') {
      const command = (currentInput as any).command as string;
      const risk = classifyBashCommand(command);
      if (risk.level === 'dangerous') {
        return {
          allowed: false,
          message: `[拒绝执行] 检测到危险操作: ${risk.reason}\n命令: ${command}`,
        };
      }
      if (risk.level === 'moderate') {
        if (this.requireApproval || ctx.approvalProvider) {
          approvalReason = `中危 Shell 命令 (${risk.reason}): ${command}`;
        } else {
          logger.warn('security.bash_moderate', { reason: risk.reason, command });
        }
      }
    }

    // 3. 关键工程配置文件写入保护
    if (this.requireApproval && (toolName === 'write_file' || toolName === 'edit_file')) {
      const target = String((currentInput as any)?.path || '');
      if (PROTECTED_CONFIG_PATTERN.test(target)) {
        approvalReason = `修改关键工程配置文件: ${target}`;
      }
    }

    // 4. Pre Hooks（支持 allow / block / modify / ask；异常时 Fail-Closed）
    const preResult = await this.hookPipeline.runPre(toolName, currentInput);
    if (preResult.action === 'block') {
      return {
        allowed: false,
        message: `[Hook 拦截] ${preResult.reason || '操作被阻止'}`,
      };
    }
    if (preResult.modifiedInput !== undefined) {
      currentInput = preResult.modifiedInput;
    }
    if (preResult.action === 'ask') {
      approvalReason = preResult.reason || `操作 ${toolName} 需要人工审批`;
    }

    // 5. HITL 人工审批（Fail-Closed：未配置审批器、超时或拒绝均阻止执行）
    if (approvalReason && !ctx.sessionApprovedTools?.has(toolName)) {
      if (!ctx.approvalProvider) {
        return {
          allowed: false,
          message: `[审批拒绝] ${approvalReason}（当前会话未配置人工审批通道，按安全策略默认拒绝）`,
        };
      }
      const approval = await requestApprovalWithTimeout(
        ctx.approvalProvider,
        {
          toolName,
          input: currentInput,
          reason: approvalReason,
          sessionId: ctx.sessionId,
        },
        {
          timeoutMs: ctx.approvalTimeoutMs ?? DEFAULT_APPROVAL_TIMEOUT_MS,
          signal: ctx.signal,
        },
      );
      if (approval.decision === 'deny') {
        return {
          allowed: false,
          message: `[人工拒绝] 未获批准执行 ${toolName}（原因: ${approval.reason || approvalReason}）。请调整方案或向用户确认。`,
        };
      }
      if (approval.decision === 'allow-session') {
        ctx.sessionApprovedTools?.add(toolName);
      }
    }

    return { allowed: true, input: currentInput };
  }

  async applyAfterExecute(toolName: string, input: unknown, output: string): Promise<string> {
    const postResult = await this.hookPipeline.runPost(toolName, input, output);
    if (postResult.modifiedOutput !== undefined) {
      return String(postResult.modifiedOutput);
    }
    return output;
  }
}
