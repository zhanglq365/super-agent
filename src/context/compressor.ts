import { generateText, type ModelMessage } from 'ai';
import { textToolResultOutput, toolResultOutputToText } from './tool-result-output.js';

/** Estimate token count: ~4 chars per token for mixed Chinese/English. */
function estimateTokens(messages: ModelMessage[]): number {
  let chars = 0;
  for (const msg of messages) {
    if (typeof msg.content === 'string') {
      chars += msg.content.length;
    } else if (Array.isArray(msg.content)) {
      for (const part of msg.content as any[]) {
        if ('text' in part && typeof part.text === 'string') {
          chars += part.text.length;
        } else if ('output' in part && part.output) {
          chars += toolResultOutputToText(part.output).length;
        } else if ('input' in part) {
          chars += JSON.stringify(part.input)?.length ?? 0;
        }
      }
    }
  }
  return Math.ceil(chars / 4);
}

// ── Layer 1: Microcompact（零模型成本替换过期大输出） ────────────────────────────

const CLEARABLE_TOOLS = new Set([
  'read_file', 'bash', 'grep', 'glob', 'list_directory',
  'edit_file', 'write_file', 'fetch_url', 'web_fetch', 'rag_search',
]);
const DEFAULT_KEEP_RECENT_TOOL_RESULTS = 3;
// 跳过已被清理/过期的占位文本，避免重复计入 cleared 统计
const ALREADY_COMPACTED_RE = /^\[(tool result cleared|tool result expired:|compacted:)/;
const ERROR_OUTPUT_RE = /error|失败|不存在|denied|refused|timeout/i;

/**
 * 保留最近 `keepRecentToolResults` 条工具结果，将更早的可清理工具输出替换为 `[tool result cleared]`。
 * 保留错误结果（匹配 ERROR_OUTPUT_RE），防止模型因“忘记失败原因”而重复执行同一错误操作。
 */
export function microcompact(
  messages: ModelMessage[],
  keepRecentToolResults = DEFAULT_KEEP_RECENT_TOOL_RESULTS,
): {
  messages: ModelMessage[];
  cleared: number;
} {
  let cleared = 0;
  const toolResultIndices: number[] = [];

  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (msg.role === 'tool' && Array.isArray(msg.content)) {
      toolResultIndices.push(i);
    }
  }

  const toClear = new Set(
    toolResultIndices.slice(
      0,
      Math.max(0, toolResultIndices.length - keepRecentToolResults),
    ),
  );

  const result = messages.map((msg, idx) => {
    if (!toClear.has(idx)) return msg;
    if (msg.role !== 'tool' || !Array.isArray(msg.content)) return msg;

    const toolName = (msg.content[0] as any)?.toolName || 'unknown';
    if (!CLEARABLE_TOOLS.has(toolName)) return msg;

    const outputText = (msg.content as any[])
      .map(p => (p.output ? toolResultOutputToText(p.output) : ''))
      .join('');

    if (!outputText || ALREADY_COMPACTED_RE.test(outputText)) return msg;
    // 保留错误现场，防止模型遗忘刚刚失败的尝试而陷入死循环
    if (ERROR_OUTPUT_RE.test(outputText)) return msg;

    cleared++;
    return {
      ...msg,
      content: msg.content.map((part: any) => ({
        ...part,
        output: textToolResultOutput('[tool result cleared]'),
      })),
    };
  });

  return { messages: result, cleared };
}

// ── Layer 2: Protocol-Safe Boundary & LLM Summarization ───────

const COMPRESS_PROMPT = `你是一个对话压缩系统。你的任务是把 Agent 和用户之间的对话历史压缩成一份结构化摘要，确保后续对话能够无缝继续。

请严格按照以下模板输出，每个字段都要填写。如果某个字段没有相关内容，写"无"：

## 用户意图
（用户在这次对话中想要完成什么）

## 已完成的操作
（Agent 执行了哪些工具调用、产生了什么结果）

## 关键发现
（读取的文件内容要点、搜索结果、命令输出中的关键信息）

## 当前状态
（对话进行到哪一步了、还有什么没做完）

## 需要保留的细节
（文件路径、变量名、配置值、错误信息等不能丢失的具体内容）

注意事项：
- 用对话中使用的语言（中文或英文）输出
- 文件路径、UUID、版本号等标识符必须原样保留，不要翻译或改写
- 不要写笼统的概述，只保留具体的、可操作的信息
- 总长度控制在 800 字以内`;

export const DEFAULT_SUMMARIZE_TOKEN_THRESHOLD = 120_000;
const DEFAULT_KEEP_RECENT_MESSAGES = 6;

export interface SummarizeOptions {
  existingSummary?: string;
  tokenThreshold?: number;
  keepRecentMessages?: number;
  signal?: AbortSignal;
}

export interface CompactionResult {
  messages: ModelMessage[];
  summary: string;
  compressedCount: number;
}

/**
 * 寻找协议安全的历史切分点（Tool-Pair Boundary Invariant）：
 * - 切分后的保留区 `messages.slice(splitIdx)` 绝不能以 `role: 'tool'` 开头（否则该 tool_result 会失去对应的 assistant tool_call，导致 LLM API 报 400 错误）；
 * - 同时兼容“多轮用户对话（对齐到 user）”和“单轮长程多步工具循环（对齐到拥有完整 tool_result 的 assistant）”。
 *
 * 例：`[user(0), assistant(1, tc1), tool(2, tc1), assistant(3, tc2), tool(4, tc2)]`
 * 若 `keepRecentMessages = 3`，裸切点 `5 - 3 = 2` 会落在 `tool(2)` 上，
 * 函数会自动回退到 `1`（`assistant(1)`），保证 `[tc1]` 调用对完整留在保留区。
 */
export function findSafeSplitIndex(
  messages: ModelMessage[],
  keepRecentMessages = DEFAULT_KEEP_RECENT_MESSAGES,
): number {
  if (messages.length <= keepRecentMessages || messages.length < 3) {
    return 0;
  }

  let idx = Math.max(1, messages.length - keepRecentMessages);

  // 若落在 tool 消息上，向前回退到发起该调用的 assistant 消息，保持 [assistant(tool-call), ...tool(tool-result)] 成对完整
  while (idx > 1 && messages[idx].role === 'tool') {
    idx--;
  }

  // 极端情况：若 idx 回退到 1 仍是 tool（例如 messages[0] 是 assistant），则向后跨过这组 tool
  while (idx < messages.length && messages[idx].role === 'tool') {
    idx++;
  }

  if (idx <= 0 || idx >= messages.length) {
    return 0;
  }

  return idx;
}

/**
 * 将单条消息序列化为供摘要模型阅读的纯文本，保留工具名与关键参数/结果，
 * 避免摘要丢失“已经查过哪些文件、执行过哪些命令”的关键轨迹。
 */
function serializeMessageForSummary(msg: ModelMessage): string {
  if (typeof msg.content === 'string') {
    return msg.content ? `**${msg.role}**: ${msg.content}` : '';
  }
  if (!Array.isArray(msg.content)) return '';

  const parts = (msg.content as any[])
    .map(part => {
      if ('text' in part && typeof part.text === 'string') {
        return part.text;
      }
      if (part.type === 'tool-call') {
        return `[调用工具 ${part.toolName}(${JSON.stringify(part.input ?? {})})]`;
      }
      if ('output' in part && part.output) {
        const text = toolResultOutputToText(part.output);
        return `[工具结果 ${part.toolName || 'tool'}]: ${text}`;
      }
      return '';
    })
    .filter(Boolean)
    .join('\n');

  return parts ? `**${msg.role}**: ${parts}` : '';
}

export async function summarize(
  model: any,
  messages: ModelMessage[],
  optionsOrExistingSummary?: string | SummarizeOptions,
): Promise<CompactionResult> {
  const opts: SummarizeOptions =
    typeof optionsOrExistingSummary === 'string'
      ? { existingSummary: optionsOrExistingSummary }
      : (optionsOrExistingSummary ?? {});

  const existingSummary = opts.existingSummary;
  const threshold = opts.tokenThreshold ?? DEFAULT_SUMMARIZE_TOKEN_THRESHOLD;
  const keepRecent = opts.keepRecentMessages ?? DEFAULT_KEEP_RECENT_MESSAGES;

  const tokenEstimate = estimateTokens(messages);
  if (tokenEstimate < threshold || messages.length <= keepRecent) {
    return { messages, summary: existingSummary || '', compressedCount: 0 };
  }

  const alignedIdx = findSafeSplitIndex(messages, keepRecent);
  if (alignedIdx === 0) {
    return { messages, summary: existingSummary || '', compressedCount: 0 };
  }

  const toCompress = messages.slice(0, alignedIdx);
  const toKeep = messages.slice(alignedIdx);

  const conversationText = toCompress
    .map(serializeMessageForSummary)
    .filter(Boolean)
    .join('\n\n');

  if (!conversationText.trim()) {
    return { messages, summary: existingSummary || '', compressedCount: 0 };
  }

  // 存在上一次摘要时做“增量滚雪球压缩”，防止多轮压缩后早期核心意图丢失
  const userPrompt = existingSummary
    ? `## 已有摘要（上一次压缩的结果）\n\n${existingSummary}\n\n## 需要压缩的新对话\n\n${conversationText}`
    : conversationText;

  try {
    const { text: summary } = await generateText({
      model,
      system: COMPRESS_PROMPT,
      prompt: userPrompt,
      abortSignal: opts.signal,
    });

    const summaryMessage: ModelMessage = {
      role: 'user',
      content: `[以下是之前对话的压缩摘要]\n\n${summary}\n\n[摘要结束，以下是最近的对话]`,
    };

    // 保持严格的角色交替：
    // - 若保留区首条是 user，中间补一条简短 assistant 确认，避免连续两条 user 消息；
    // - 若保留区首条是 assistant（如单轮多步工具调用），[user(summary), assistant(tool-call), tool(result)...] 天然合法交替。
    const bridgeMessages: ModelMessage[] =
      toKeep[0]?.role === 'user'
        ? [
            summaryMessage,
            { role: 'assistant', content: '我已了解上述对话历史摘要，请继续。' },
          ]
        : [summaryMessage];

    const newMessages: ModelMessage[] = [...bridgeMessages, ...toKeep];

    return {
      messages: newMessages,
      summary,
      compressedCount: toCompress.length,
    };
  } catch (err) {
    console.error('[Compaction] LLM 摘要失败:', err);
    return { messages, summary: existingSummary || '', compressedCount: 0 };
  }
}

export { estimateTokens };
