import { createDashScopeEmbedder, createMockEmbedder, type EmbeddingFn } from './embedder.js';
import {
  SqliteVectorStore,
  type DirectorySyncSummary,
  type DocumentSyncResult,
  type HybridSearchOptions,
  type SearchResult,
  type SqliteVectorStoreOptions,
} from './sqlite-store.js';

export interface KnowledgeBaseOptions extends SqliteVectorStoreOptions {
  dbPath?: string;
  embedFn?: EmbeddingFn;
  apiKey?: string;
}

/**
 * 知识库深模块：
 * 将 SqliteVectorStore 与 EmbeddingFn 绑定为单一语义实体，
 * 调用方无需在 sync / search / ragTools 之间反复成对传递 (vectorStore, embedFn)。
 */
export class KnowledgeBase {
  readonly store: SqliteVectorStore;
  readonly embedFn: EmbeddingFn;

  constructor(store: SqliteVectorStore, embedFn: EmbeddingFn) {
    this.store = store;
    this.embedFn = embedFn;
  }

  static create(options: KnowledgeBaseOptions = {}): KnowledgeBase {
    const store = new SqliteVectorStore(options.dbPath, {
      dimensions: options.dimensions,
      embeddingModel: options.embeddingModel,
      batchSize: options.batchSize,
    });
    const embedFn =
      options.embedFn ??
      (options.apiKey
        ? createDashScopeEmbedder(options.apiKey, {
            model: options.embeddingModel,
            dimensions: options.dimensions,
            batchSize: options.batchSize,
          })
        : createMockEmbedder(options.dimensions));
    return new KnowledgeBase(store, embedFn);
  }

  syncDocument(source: string, text: string): Promise<DocumentSyncResult> {
    return this.store.syncDocument(source, text, this.embedFn);
  }

  syncDirectory(docsDir: string): Promise<DirectorySyncSummary> {
    return this.store.syncDirectory(docsDir, this.embedFn);
  }

  search(
    query: string,
    topK = 5,
    options?: HybridSearchOptions,
  ): Promise<SearchResult[]> {
    return this.store.hybridSearch(this.embedFn, query, topK, options);
  }

  deleteBySource(source: string): number {
    return this.store.deleteBySource(source);
  }

  size(): number {
    return this.store.size();
  }

  sources(): string[] {
    return this.store.sources();
  }

  clear(): void {
    this.store.clear();
  }

  close(): void {
    this.store.close();
  }
}
