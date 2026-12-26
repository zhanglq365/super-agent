import type { AgentLoopEvent } from './loop.js';

export interface CliLoopRendererOptions {
  /** 可选前缀标签（如子 Agent 或 Cron 标识），传入时采用紧凑日志模式，不流式直出文本 */
  tag?: string;
  /** 可选自定义输出函数（便于测试注入，默认使用 console.log / process.stdout.write） */
  log?: (line: string) => void;
  writeStdout?: (text: string) => void;
}

/**
 * 终端渲染适配器（CLI onEvent Adapter）：
 * 将 agentLoop 产出的结构化事件渲染为人类可读的终端输出与 ANSI 样式，
 * 让核心状态机 agentLoop 保持 100% 无头（Headless），零 stdout/ANSI 耦合。
 */
export function createCliLoopRenderer(
  options: CliLoopRendererOptions = {},
): (event: AgentLoopEvent) => void {
  const tag = options.tag;
  const prefix = tag ? `  ${tag} ` : '';
  const log = options.log ?? ((line: string) => console.log(line));
  const writeStdout =
    options.writeStdout ?? ((text: string) => { process.stdout.write(text); });

  let stepHasText = false;

  return (event: AgentLoopEvent) => {
    switch (event.type) {
      case 'step-start':
        stepHasText = false;
        if (tag) {
          log(`${prefix}Step ${event.step}/${event.maxSteps}${event.isSummaryStep ? ' (总结)' : ''}`);
        } else {
          log(`\n--- Step ${event.step} ---`);
        }
        break;

      case 'context-compacted': {
        const { report } = event;
        log(
          `  [ContextGuard:${report.action}] ~${report.beforeTokens} → ~${report.afterTokens} tokens` +
            (report.microCleared > 0 ? ` · 清理旧工具输出 ${report.microCleared} 条` : '') +
            (report.compressedCount > 0 ? ` · 摘要折叠 ${report.compressedCount} 条消息` : ''),
        );
        break;
      }

      case 'text-delta':
        stepHasText = true;
        if (!tag) writeStdout(event.text);
        break;

      case 'tool-call':
        if (tag) {
          const argsPreview = JSON.stringify(event.input).slice(0, 80);
          log(`${prefix}调用 ${event.toolName}(${argsPreview})`);
        } else {
          log(`  [调用: ${event.toolName}(${JSON.stringify(event.input)})]`);
        }
        break;

      case 'tool-result': {
        if (tag) break;
        const output =
          typeof event.output === 'string' ? event.output : JSON.stringify(event.output);
        const isSubAgent = event.toolName === 'spawn_agent';
        const preview = isSubAgent
          ? output
          : output.length > 120
            ? output.slice(0, 120) + '...'
            : output;
        log(`  [结果: ${event.toolName}] ${preview}`);
        break;
      }

      case 'loop-detected':
        log(`  ${event.message}`);
        break;

      case 'retry':
        log(`  [重试] 第 ${event.attempt}/${event.maxRetries} 次，${event.delayMs}ms 后...`);
        break;

      case 'model-fallback':
        log(`  [模型降级] ${event.fromModel} 连续失败，已自动切换至备用模型 ${event.toModel}`);
        break;

      case 'step-finish': {
        if (tag) break;
        const { usage, cost, totalTokens, tokenBudget, hasToolCall } = event;
        if (cost !== undefined && (usage.cacheReadTokens > 0 || usage.cacheWriteTokens > 0)) {
          const cacheTag =
            usage.cacheReadTokens > 0
              ? `\x1b[38;5;36m✓ cache hit\x1b[0m`
              : `\x1b[38;5;220m✎ cache write\x1b[0m`;
          const detail =
            usage.cacheReadTokens > 0
              ? `read ${usage.cacheReadTokens}`
              : `write ${usage.cacheWriteTokens}`;
          log(`  [${cacheTag}] ${detail} tokens · 本步 $${cost.toFixed(5)}`);
        }
        if (totalTokens !== undefined && tokenBudget && totalTokens > tokenBudget * 0.9) {
          log(
            `  [Token] ${totalTokens}/${tokenBudget} (${Math.round((totalTokens / tokenBudget) * 100)}%)`,
          );
        }
        if (hasToolCall && (!tokenBudget || (totalTokens ?? 0) <= tokenBudget)) {
          log('  → 继续下一步...');
        }
        break;
      }

      case 'stopped':
        switch (event.reason) {
          case 'aborted':
            if (tag) log(`${prefix}已取消`);
            break;
          case 'loop-critical':
            if (!tag) log('\n[循环检测触发，Agent 已停止]');
            break;
          case 'token-budget':
            if (!tag) log('\n[Token 预算耗尽]');
            break;
          case 'completed':
            if (!tag && stepHasText) log('');
            break;
          case 'max-steps':
            if (tag) {
              log(`${prefix}达到步数上限`);
            } else {
              log('\n[达到最大步数]');
            }
            break;
        }
        break;
    }
  };
}
