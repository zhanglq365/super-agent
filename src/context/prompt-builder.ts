export interface PromptContext {
  toolCount: number;
  deferredToolSummary: string;
  sessionMessageCount?: number;
  sessionId: string;
}

export type PipeFn = (ctx: PromptContext) => string | null;

/**
 * 将动态注入的系统级上下文（如临时激活的 Skill、状态提醒）包装为 `<system-reminder>` 标签。
 * 放在对话流尾部而非 System Prompt 中，既能保持模型对约束的注意力，又不会击穿前缀 KV Cache。
 */
export function wrapSystemReminder(content: string): string {
  return `<system-reminder>\n${content.trim()}\n</system-reminder>`;
}

/**
 * 模块化提示词构建器（KV-Cache 友好架构）：
 * - `pipe()` 注册**静态前缀段（Static System Prefix）**：在同一会话内保持字节级稳定，确保最大化命中大模型 KV Cache；
 * - `dynamicPipe()` 注册**动态尾部提醒（Dynamic Tail Reminder）**：用于随轮次变化的状态或临时激活内容，作为消息流尾部注入，避免击穿系统前缀缓存。
 */
export class PromptBuilder {
  private staticPipes: Array<{ name: string; fn: PipeFn }> = [];
  private dynamicPipes: Array<{ name: string; fn: PipeFn }> = [];

  pipe(name: string, fn: PipeFn): this {
    this.staticPipes.push({ name, fn });
    return this;
  }

  dynamicPipe(name: string, fn: PipeFn): this {
    this.dynamicPipes.push({ name, fn });
    return this;
  }

  /** 仅构建静态前缀段（System Prompt），同一会话内应跨轮次字节级稳定。 */
  build(ctx: PromptContext): string {
    const sections: string[] = [];

    for (const { fn } of this.staticPipes) {
      const result = fn(ctx);
      if (result !== null) {
        sections.push(result);
      }
    }

    return sections.join('\n\n');
  }

  /** 构建动态尾部提醒段（供调用方作为消息流尾部注入，避免污染静态 System Prompt）。 */
  buildDynamicReminder(ctx: PromptContext): string | null {
    const sections: string[] = [];

    for (const { fn } of this.dynamicPipes) {
      const result = fn(ctx);
      if (result !== null) {
        sections.push(result);
      }
    }

    if (sections.length === 0) return null;
    return wrapSystemReminder(sections.join('\n\n'));
  }

  debug(ctx: PromptContext): void {
    console.log('\n=== Prompt Pipe Debug ===');
    console.log('  [Static Prefix Pipes]');
    for (const { name, fn } of this.staticPipes) {
      const result = fn(ctx);
      const status = result !== null ? `[ON] ${result.length} chars` : '[OFF]';
      console.log(`    ${name}: ${status}`);
    }
    if (this.dynamicPipes.length > 0) {
      console.log('  [Dynamic Tail Pipes]');
      for (const { name, fn } of this.dynamicPipes) {
        const result = fn(ctx);
        const status = result !== null ? `[ON] ${result.length} chars` : '[OFF]';
        console.log(`    ${name}: ${status}`);
      }
    }
    console.log('========================\n');
  }
}

// ── 预定义的静态前缀 Pipe（跨轮次字节级稳定） ────────────────────────

export function coreRules(): PipeFn {
  return () => `你是 Super Agent，一个有工具调用能力的 AI 助手。
你的行为准则：
- 先读文件再修改，不要凭记忆编辑
- 不要加没被要求的功能
- 工具调用失败时，换一个思路而不是重复同样的操作
- 回答要简洁直接`;
}

export function toolGuide(): PipeFn {
  return (ctx) => {
    if (ctx.toolCount === 0 && !ctx.deferredToolSummary) return null;
    // 注意：此处不嵌入随 tool_search 动态跳变的精确数字，避免解锁工具时无谓改写 System Prompt
    return `你可以调用工具完成任务。需要操作本地文件时使用内置工具，需要访问外部服务时使用 MCP 或插件工具。`;
  };
}

export function deferredTools(): PipeFn {
  return (ctx) => {
    if (!ctx.deferredToolSummary) return null;
    return `如果你需要的工具尚未激活，请先调用 tool_search 工具（支持精确工具名或自然语言关键词搜索）获取完整定义。${ctx.deferredToolSummary}`;
  };
}

export function sessionContext(): PipeFn {
  return (ctx) => {
    if (!ctx.sessionId) return null;
    // 仅保留会话期内恒定不变的 sessionId，移除每轮递增的 sessionMessageCount，防止每轮击穿 KV Cache
    return `[会话标识] 当前会话: ${ctx.sessionId}`;
  };
}
