import { extractUserIdFromSession, type MemoryStore } from '../memory/store.js';
import type { PromptContext } from './prompt-builder.js';

export interface KnowledgeBaseSummarySource {
  size(): number;
  sources(): string[];
}

/**
 * 按会话推导出的 userId 构建隔离的记忆提示词片段，
 * 确保多用户并发时用户 A 的私有记忆绝不注入用户 B 的 System Prompt。
 */
export function memoryContext(memoryStore: MemoryStore): (ctx: PromptContext) => string | null {
  return (ctx: PromptContext) => {
    const userId = extractUserIdFromSession(ctx.sessionId);
    return memoryStore.buildPromptSection({ userId });
  };
}

export function ragContext(kb: KnowledgeBaseSummarySource): (ctx: PromptContext) => string | null {
  return () => {
    const size = kb.size();
    if (size === 0) return null;
    const sources = kb.sources();
    return `[知识库] 已导入 ${size} 个文档片段（来源: ${sources.join(', ')}）。使用 rag_search 工具搜索知识库，回答时请保留片段的引用出处（如 [source#section:L10-L25]）。`;
  };
}
