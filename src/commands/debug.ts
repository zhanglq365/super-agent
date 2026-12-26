import { setCacheEnabled } from '../mock-model.js';
import { estimateMessageTokens } from '../context/defense.js';
import { ContextGuard } from '../context/guard.js';
import type { CommandHandler } from './index.js';

export const debugCommands: CommandHandler[] = [
  (cmd, ctx) => {
    if (cmd !== '模拟长对话' && cmd !== 'sim') return false;
    const now = Date.now();
    console.log('\n[模拟] 注入 20 条历史消息（含大量工具结果）...');
    for (let i = 0; i < 5; i++) {
      const age = (20 - i * 4) * 60 * 1000;
      const idx = ctx.messages.length;
      ctx.messages.push({ role: 'user', content: `第 ${i + 1} 轮：帮我读文件 file-${i}.ts` });
      ctx.timestamps.set(idx, now - age);
      ctx.messages.push({ role: 'assistant', content: [{ type: 'tool-call' as const, toolCallId: `sim-${i}`, toolName: 'read_file', input: { path: `file-${i}.ts` } }] });
      ctx.timestamps.set(idx + 1, now - age);
      const bigContent = `// file-${i}.ts\n` + 'export function handler() {\n  // ...\n}\n'.repeat(200);
      ctx.messages.push({ role: 'tool', content: [{ type: 'tool-result' as const, toolCallId: `sim-${i}`, toolName: 'read_file', output: bigContent as any }] });
      ctx.timestamps.set(idx + 2, now - age);
      ctx.messages.push({ role: 'assistant', content: [{ type: 'text' as const, text: `文件 file-${i}.ts 的内容已读取。` }] });
      ctx.timestamps.set(idx + 3, now - age);
    }
    console.log(`[模拟完成] ${ctx.messages.length} 条消息, ~${estimateMessageTokens(ctx.messages)} tokens\n`);
    return true;
  },

  (cmd, ctx) => {
    if (cmd !== '执行防线' && cmd !== 'defend') return false;
    console.log('\n--- 执行上下文防线 ---');
    const guard = ctx.contextGuard ?? new ContextGuard();
    // 原地修改 ctx.messages（修复此前 ctx.messages = def.messages 丢失外部数组引用的 Bug）
    const report = guard.pruneLocal({
      messages: ctx.messages,
      timestamps: ctx.timestamps,
    });
    console.log(`  [Stage 0] 尾部超大结果截断: ${report.singleTruncated} 条`);
    console.log(`  [Local] TTL 修剪: ${report.ttlPruned} 条, Microcompact 清理: ${report.microCleared} 条`);
    console.log(
      `  [结果] ~${report.beforeTokens} → ~${report.afterTokens} tokens (节省 ${report.beforeTokens - report.afterTokens})\n`,
    );
    return true;
  },

  (cmd, ctx) => {
    if (cmd !== 'status' && cmd !== '查看状态') return false;
    const tokens = estimateMessageTokens(ctx.messages);
    const memCount = ctx.memoryStore?.list().length ?? 0;
    console.log(`\n[状态] ${ctx.messages.length} 条消息, ~${tokens} tokens, ${memCount} 条记忆\n`);
    return true;
  },

  (cmd) => {
    if (cmd === '/cache off' || cmd === 'cache off') { setCacheEnabled(false); console.log('\n  已关闭 cache 模拟\n'); return true; }
    if (cmd === '/cache on' || cmd === 'cache on') { setCacheEnabled(true); console.log('\n  已开启 cache 模拟\n'); return true; }
    return false;
  },
];
