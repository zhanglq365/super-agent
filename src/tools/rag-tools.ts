import fs from 'node:fs/promises';
import type { ToolDefinition, ToolExecutionContext } from './registry.js';
import { formatChunkCitation } from '../rag/chunker.js';
import type { EmbeddingFn } from '../rag/embedder.js';
import { KnowledgeBase } from '../rag/knowledge-base.js';
import type { HybridSearchOptions, RerankerFn, SqliteVectorStore } from '../rag/sqlite-store.js';
import { resolveWorkspacePath } from '../security/sandbox.js';

export interface RagToolsOptions {
  /** 可选外部精排器（如 DashScope gte-rerank） */
  reranker?: RerankerFn;
  /** 最低相关度底线配置 */
  minVectorScore?: number;
}

export function createRagTools(
  knowledgeBase: KnowledgeBase,
  options?: RagToolsOptions,
): ToolDefinition[];
export function createRagTools(
  vectorStore: SqliteVectorStore,
  embedFn: EmbeddingFn,
  options?: RagToolsOptions,
): ToolDefinition[];
export function createRagTools(
  kbOrStore: KnowledgeBase | SqliteVectorStore,
  embedFnOrOptions?: EmbeddingFn | RagToolsOptions,
  maybeOptions: RagToolsOptions = {},
): ToolDefinition[] {
  const kb =
    kbOrStore instanceof KnowledgeBase
      ? kbOrStore
      : new KnowledgeBase(kbOrStore, embedFnOrOptions as EmbeddingFn);
  const options: RagToolsOptions =
    kbOrStore instanceof KnowledgeBase
      ? ((embedFnOrOptions as RagToolsOptions | undefined) ?? {})
      : maybeOptions;

  const ragIngestTool: ToolDefinition = {
    name: 'rag_ingest',
    description:
      '将工作区内的文档增量同步到知识库（基于 SHA-256 内容指纹：未变化跳过，修改则原子替换旧片段）。',
    parameters: {
      type: 'object',
      properties: { path: { type: 'string', description: '工作区内的文档路径' } },
      required: ['path'],
      additionalProperties: false,
    },
    isConcurrencySafe: false,
    isReadOnly: false,
    execute: async ({ path }: { path: string }, ctx?: ToolExecutionContext) => {
      try {
        const { resolvedPath, relativePath } = await resolveWorkspacePath(path, {
          workspaceRoot: ctx?.workspaceRoot,
          mustExist: true,
        });
        const text = await fs.readFile(resolvedPath, 'utf-8');
        const sync = await kb.syncDocument(relativePath, text);
        if (sync.status === 'unchanged') {
          return `文档 "${relativePath}" 内容未变化，已跳过重复导入（${sync.chunkCount} 个片段，知识库共 ${kb.size()} 个片段）。`;
        }
        const verb = sync.status === 'updated' ? '已增量更新' : '已导入';
        return `${verb} ${sync.chunkCount} 个文档片段（来源: ${relativePath}）。知识库共 ${kb.size()} 个片段。`;
      } catch (e: any) {
        return `导入失败: ${e.message}`;
      }
    },
  };

  const ragSearchTool: ToolDefinition = {
    name: 'rag_search',
    description:
      '从知识库中执行 RRF 混合检索（向量 + FTS5 安全关键词 + 相关度底线过滤）。返回带章节和行号的引用片段。',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: '搜索查询（支持自然语言、错误码与特殊符号）' },
        top_k: { type: 'number', description: '返回结果数量（默认 5）' },
      },
      required: ['query'],
      additionalProperties: false,
    },
    isConcurrencySafe: true,
    isReadOnly: true,
    maxResultChars: 8_000,
    execute: async ({ query, top_k }: { query: string; top_k?: number }) => {
      if (kb.size() === 0) return '知识库为空，请先使用 rag_ingest 导入文档。';

      const searchOpts: HybridSearchOptions = {
        reranker: options.reranker,
        minVectorScore: options.minVectorScore,
      };
      const results = await kb.search(query, top_k || 5, searchOpts);
      if (results.length === 0) {
        return `知识库中未找到与 "${query}" 高相关的内容，请勿凭空编造。`;
      }

      const formatted = results.map((r, i) => {
        const citation = formatChunkCitation(r.chunk);
        return (
          `[${i + 1}] 引用: [${citation}] | RRF分: ${r.score.toFixed(3)} ` +
          `(向量相似度: ${r.vectorScore.toFixed(2)}, 关键词: ${r.keywordScore.toFixed(2)})\n` +
          `${r.chunk.text}`
        );
      });

      return formatted.join('\n\n---\n\n');
    },
  };

  return [ragIngestTool, ragSearchTool];
}
