import { buildContextSnapshot, renderContextView, renderUsageView } from '../context/view.js';
import { ContextGuard } from '../context/guard.js';
import type { CommandHandler } from './index.js';

export const contextCommands: CommandHandler[] = [
  (cmd, ctx) => {
    if (cmd !== '/context' && cmd !== 'context') return false;
    const SYSTEM = ctx.builder.build(ctx.makePromptCtx());
    const memoryChars = ctx.memoryStore?.buildPromptSection().length ?? 0;
    const snapshot = buildContextSnapshot({
      modelName: process.env.DASHSCOPE_API_KEY ? 'Qwen Plus' : 'Mock Model (开发用)',
      modelId: process.env.DASHSCOPE_API_KEY ? 'qwen3-6-plus' : 'mock-model',
      windowTokens: 200_000,
      systemPromptChars: SYSTEM.length,
      toolDescriptionChars: ctx.registry
        .getActiveTools()
        .reduce(
          (a, t) =>
            a +
            t.name.length +
            (t.description?.length || 0) +
            JSON.stringify(t.parameters || {}).length,
          0,
        ),
      memoryChars,
      skillsChars: 0,
      messages: ctx.messages,
    });
    console.log(renderContextView(snapshot));
    return true;
  },

  (cmd, ctx) => {
    if (cmd !== '/usage' && cmd !== 'usage') return false;
    console.log(renderUsageView(ctx.tracker));
    return true;
  },

  // 手动触发一次完整的“两段式压缩”：统一由 ContextGuard 执行，同步更新摘要、timestamps 与检查点
  (cmd, ctx) => {
    if (cmd !== '/compact' && cmd !== 'compact') return false;
    const beforeCount = ctx.messages.length;
    const guard = ctx.contextGuard ?? new ContextGuard();

    guard
      .forceCompact({
        model: ctx.model,
        messages: ctx.messages,
        timestamps: ctx.timestamps,
        keepRecentMessages: 4,
      })
      .then((report) => {
        if (report.compressedCount > 0 && report.summary && report.keptMessages) {
          ctx.sessionStore.appendCompaction(report.summary, report.keptMessages);
        }
        console.log(
          `\n[compact] 消息: ${beforeCount} → ${ctx.messages.length} 条 | ` +
            `清理旧工具结果: ${report.microCleared} 条 | 摘要折叠: ${report.compressedCount} 条 | ` +
            `Token: ~${report.beforeTokens} → ~${report.afterTokens}\n`,
        );
        ctx.ask();
      });

    return 'async';
  },
];
