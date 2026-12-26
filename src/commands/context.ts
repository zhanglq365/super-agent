import { buildContextSnapshot, renderContextView, renderUsageView } from '../context/view.js';
import { estimateMessageTokens } from '../context/defense.js';
import { microcompact, summarize } from '../context/compressor.js';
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

  // 手动触发一次完整的“两段式压缩”：先 microcompact 清理旧工具大输出，再无阈值执行 LLM 结构化摘要并落盘检查点
  (cmd, ctx) => {
    if (cmd !== '/compact' && cmd !== 'compact') return false;
    const beforeTokens = estimateMessageTokens(ctx.messages);
    const beforeCount = ctx.messages.length;

    const micro = microcompact(ctx.messages);
    ctx.messages.splice(0, ctx.messages.length, ...micro.messages);

    summarize(ctx.model, ctx.messages, {
      existingSummary: ctx.contextGuard?.getSummary() || undefined,
      tokenThreshold: 0,
      keepRecentMessages: 4,
    }).then((comp) => {
      if (comp.compressedCount > 0) {
        ctx.messages.splice(0, ctx.messages.length, ...comp.messages);
        ctx.sessionStore.appendCompaction(comp.summary, [...ctx.messages]);
      }
      const afterTokens = estimateMessageTokens(ctx.messages);
      console.log(
        `\n[compact] 消息: ${beforeCount} → ${ctx.messages.length} 条 | ` +
          `清理旧工具结果: ${micro.cleared} 条 | 摘要折叠: ${comp.compressedCount} 条 | ` +
          `Token: ~${beforeTokens} → ~${afterTokens}\n`,
      );
      ctx.ask();
    });

    return 'async';
  },
];
