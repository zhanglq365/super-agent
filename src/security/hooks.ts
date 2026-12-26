import { logger } from '../observability/logger.js';

export type HookAction = 'allow' | 'block' | 'modify' | 'ask';

export interface HookResult {
  action: HookAction;
  reason?: string;
  modifiedInput?: unknown;
  modifiedOutput?: unknown;
}

export type PreToolHook = (toolName: string, input: unknown) => HookResult | Promise<HookResult>;
export type PostToolHook = (toolName: string, input: unknown, output: unknown) => HookResult | Promise<HookResult>;

export class HookPipeline {
  private preHooks: Array<{ name: string; fn: PreToolHook }> = [];
  private postHooks: Array<{ name: string; fn: PostToolHook }> = [];

  registerPre(name: string, fn: PreToolHook): void {
    this.preHooks.push({ name, fn });
  }

  registerPost(name: string, fn: PostToolHook): void {
    this.postHooks.push({ name, fn });
  }

  async runPre(toolName: string, input: unknown): Promise<HookResult> {
    let currentInput = input;
    let wasModified = false;

    for (const hook of this.preHooks) {
      try {
        const result = await hook.fn(toolName, currentInput);
        if (result.action === 'block') {
          logger.warn('hook.pre_blocked', { hook: hook.name, toolName, reason: result.reason });
          return result;
        }
        if (result.action === 'ask') {
          return {
            action: 'ask',
            reason: result.reason || `Hook "${hook.name}" 要求人工审批`,
            modifiedInput: wasModified ? currentInput : result.modifiedInput,
          };
        }
        if (result.action === 'modify' && result.modifiedInput !== undefined) {
          currentInput = result.modifiedInput;
          wasModified = true;
          logger.debug('hook.pre_modified', { hook: hook.name, toolName });
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        logger.error('hook.pre_error_fail_closed', { hook: hook.name, toolName, error: msg });
        return {
          action: 'block',
          reason: `安全 Hook "${hook.name}" 执行异常（已 Fail-Closed 拦截）: ${msg}`,
        };
      }
    }

    return wasModified
      ? { action: 'modify', modifiedInput: currentInput }
      : { action: 'allow' };
  }

  async runPost(toolName: string, input: unknown, output: unknown): Promise<HookResult> {
    let currentOutput = output;

    for (const hook of this.postHooks) {
      try {
        const result = await hook.fn(toolName, input, currentOutput);
        if (result.action === 'modify' && result.modifiedOutput !== undefined) {
          currentOutput = result.modifiedOutput;
          logger.debug('hook.post_modified', { hook: hook.name, toolName });
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        logger.error('hook.post_error', { hook: hook.name, toolName, error: msg });
      }
    }

    return { action: 'allow', modifiedOutput: currentOutput };
  }

  list(): { pre: string[]; post: string[] } {
    return {
      pre: this.preHooks.map(h => h.name),
      post: this.postHooks.map(h => h.name),
    };
  }
}
