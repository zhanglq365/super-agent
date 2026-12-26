import crypto from 'node:crypto';
import { mkdirSync } from 'node:fs';
import fs from 'node:fs/promises';
import { dirname, join } from 'node:path';
import Database from 'better-sqlite3';
import * as sqliteVec from 'sqlite-vec';
import { chunkDocument, type Chunk } from './chunker.js';
import { cosineSimilarity, DIMS, embed, type EmbeddingFn } from './embedder.js';

export interface StoredChunk extends Chunk {
  embedding: number[];
  addedAt: number;
}

export interface SearchResult {
  chunk: StoredChunk;
  score: number;
  vectorScore: number;
  keywordScore: number;
}

const MMR_LAMBDA = 0.7;

export function mmrSelect(results: SearchResult[], topK: number): SearchResult[] {
  if (results.length <= topK) return results;

  const selected: SearchResult[] = [results[0]];
  const remaining = results.slice(1);

  while (selected.length < topK && remaining.length > 0) {
    let bestIdx = 0;
    let bestMmr = -Infinity;

    for (let i = 0; i < remaining.length; i++) {
      const relevance = remaining[i].score;
      const maxSim = Math.max(
        ...selected.map(s => jaccardSimilarity(s.chunk.text, remaining[i].chunk.text)),
      );
      const mmr = MMR_LAMBDA * relevance - (1 - MMR_LAMBDA) * maxSim;
      if (mmr > bestMmr) {
        bestMmr = mmr;
        bestIdx = i;
      }
    }

    selected.push(remaining[bestIdx]);
    remaining.splice(bestIdx, 1);
  }

  return selected;
}

function jaccardSimilarity(a: string, b: string): number {
  const setA = new Set(tokenizeForFts(a));
  const setB = new Set(tokenizeForFts(b));
  let intersection = 0;
  for (const token of setA) {
    if (setB.has(token)) intersection++;
  }
  const union = setA.size + setB.size - intersection;
  return union === 0 ? 0 : intersection / union;
}

export type RerankerFn = (
  query: string,
  candidates: SearchResult[],
) => Promise<SearchResult[]>;

export interface SqliteVectorStoreOptions {
  /** Embedding 向量维度，必须与当前使用的 Embedder 保持一致（默认 128） */
  dimensions?: number;
  /** Embedding 模型名称，记录在 store_meta 中用于一致性校验 */
  embeddingModel?: string;
  /** 单次向 Embedder 批量发送的文本条数（默认 10） */
  batchSize?: number;
}

export interface HybridSearchOptions {
  /** RRF 平滑常数 k（工业经验值 60，抑制单路极端排名波动） */
  rrfK?: number;
  /** 向量召回在 RRF 中的权重（默认 1.0） */
  vectorWeight?: number;
  /** 关键词召回在 RRF 中的权重（默认 1.0） */
  keywordWeight?: number;
  /**
   * 相关性最低阈值（Score Floor）：
   * 当候选片段既未命中任何关键词，原始向量相似度又低于此阈值时直接丢弃，
   * 避免无关提问被强行塞入低相关片段诱导模型幻觉。
   */
  minVectorScore?: number;
  /** 可选精排器（如 DashScope gte-rerank），在 RRF 合并后、MMR 去重前执行 */
  reranker?: RerankerFn;
}

export interface DocumentSyncResult {
  source: string;
  status: 'added' | 'updated' | 'unchanged';
  chunkCount: number;
  contentHash: string;
}

export interface DirectorySyncSummary {
  added: string[];
  updated: string[];
  unchanged: string[];
  removed: string[];
  totalChunks: number;
}

const DEFAULT_RRF_K = 60;
const DEFAULT_MIN_VECTOR_SCORE = 0.15;

/**
 * 计算文档内容的 SHA-256 摘要，用于增量同步判断是否需要重新分块与向量化。
 */
export function sha256Text(text: string): string {
  return crypto.createHash('sha256').update(text, 'utf-8').digest('hex');
}

/**
 * 中英文混合分词器（用于 FTS5 索引与查询双端对齐）：
 * - 英文/数字/连字符/下划线保留完整词元（如 `ERR_TIMEOUT`、`429`、`sqlite-vec`）；
 * - 中文连续片段生成二元组（Bigram），解决 SQLite FTS5 默认 unicode61 分词器对无空格中文长句无法按词切分的问题。
 */
export function tokenizeForFts(text: string): string[] {
  const tokens: string[] = [];
  const lower = text.toLowerCase();
  let asciiBuf = '';
  const cjkChars: string[] = [];

  const flushAscii = () => {
    if (!asciiBuf) return;
    // 剔除纯连字符/下划线噪声（如 "---"），仅保留包含字母或数字的有效词元
    if (/[a-z0-9]/.test(asciiBuf)) {
      tokens.push(asciiBuf);
      // 同时切分复合标识符中的子词（如 `error_code` → `error`, `code`）提升召回
      if (/[_-]/.test(asciiBuf)) {
        for (const part of asciiBuf.split(/[_-]+/)) {
          if (part.length >= 2 && /[a-z0-9]/.test(part)) tokens.push(part);
        }
      }
    }
    asciiBuf = '';
  };

  const flushCjk = () => {
    if (cjkChars.length === 1) {
      tokens.push(cjkChars[0]);
    } else if (cjkChars.length > 1) {
      for (let i = 0; i < cjkChars.length - 1; i++) {
        tokens.push(cjkChars[i] + cjkChars[i + 1]);
      }
    }
    cjkChars.length = 0;
  };

  for (const ch of lower) {
    if (/[a-z0-9_-]/.test(ch)) {
      flushCjk();
      asciiBuf += ch;
    } else if (/[\u4e00-\u9fff]/.test(ch)) {
      flushAscii();
      cjkChars.push(ch);
    } else {
      flushAscii();
      flushCjk();
    }
  }
  flushAscii();
  flushCjk();

  return Array.from(new Set(tokens.filter(t => t.length > 0)));
}

/**
 * 构造写入 FTS5 虚拟表的索引文本（原始展示正文保留在 chunks.text，互不影响）。
 */
function buildFtsIndexText(text: string): string {
  return tokenizeForFts(text).join(' ');
}

/**
 * 构造绝对安全的 FTS5 MATCH 查询串：
 * 1. 先经 tokenizeForFts 提取纯词元，剥离所有 FTS5 运算符（`"`, `:`, `-`, `*`, `^`, `?`, `AND`/`OR`/`NOT` 等）；
 * 2. 每个词元用双引号包裹并以 OR 拼接，保证任意用户输入（含代码片段、报错栈、特殊符号）永不触发 `fts5: syntax error`。
 */
export function buildSafeFtsQuery(query: string): string {
  const tokens = tokenizeForFts(query).slice(0, 24);
  if (tokens.length === 0) return '';
  return tokens
    .map(tok => `"${tok.replace(/"/g, '""')}"`)
    .join(' OR ');
}

export class SqliteVectorStore {
  private db: Database.Database;
  readonly dimensions: number;
  readonly embeddingModel: string;
  private readonly batchSize: number;

  constructor(dbPath: string = '.data/knowledge.db', options: SqliteVectorStoreOptions = {}) {
    this.dimensions = options.dimensions ?? DIMS;
    this.embeddingModel = options.embeddingModel ?? 'text-embedding-v3';
    this.batchSize = options.batchSize ?? 10;

    if (dbPath !== ':memory:') {
      mkdirSync(dirname(dbPath), { recursive: true });
    }
    this.db = new Database(dbPath);
    // 生产并发加固：开启 WAL 日志模式（读写互不阻塞）与 5s 忙等待超时，防止并发下抛出 SQLITE_BUSY
    this.db.pragma('journal_mode = WAL');
    this.db.pragma('synchronous = NORMAL');
    this.db.pragma('busy_timeout = 5000');
    sqliteVec.load(this.db); // 加载 sqlite-vec 原生向量检索扩展
    this.createTables();
    this.ensureSchemaCompatibility();
  }

  private createTables(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS store_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS documents (
        source TEXT PRIMARY KEY,
        content_hash TEXT NOT NULL,
        chunk_count INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        source TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        section TEXT,
        start_line INTEGER,
        end_line INTEGER,
        embedding TEXT NOT NULL,
        model TEXT NOT NULL DEFAULT 'text-embedding-v3',
        updated_at INTEGER NOT NULL
      );

      CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
        id TEXT PRIMARY KEY,
        embedding FLOAT[${this.dimensions}]
      );

      CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        text, id UNINDEXED, source UNINDEXED
      );
    `);
  }

  /**
   * 兼容平滑迁移：
   * 1. 若打开历史旧库缺少 section/start_line/end_line 列，自动执行 ALTER TABLE 补齐；
   * 2. 校验 store_meta 中持久化的 embedding_dims 与当前实例一致，防止维度错配导致向量检索崩溃。
   */
  private ensureSchemaCompatibility(): void {
    const columns = (this.db.prepare('PRAGMA table_info(chunks)').all() as Array<{ name: string }>)
      .map(c => c.name);
    if (!columns.includes('section')) {
      this.db.exec('ALTER TABLE chunks ADD COLUMN section TEXT');
    }
    if (!columns.includes('start_line')) {
      this.db.exec('ALTER TABLE chunks ADD COLUMN start_line INTEGER');
    }
    if (!columns.includes('end_line')) {
      this.db.exec('ALTER TABLE chunks ADD COLUMN end_line INTEGER');
    }

    const existingDims = this.getMeta('embedding_dims');
    if (existingDims && Number(existingDims) !== this.dimensions) {
      throw new Error(
        `向量库维度不匹配：数据库为 ${existingDims} 维，当前配置为 ${this.dimensions} 维。请保持维度一致或清空重建知识库。`,
      );
    }
    if (!existingDims) {
      this.setMeta('embedding_dims', String(this.dimensions));
    }
    this.setMeta('embedding_model', this.embeddingModel);
  }

  private getMeta(key: string): string | undefined {
    const row = this.db.prepare('SELECT value FROM store_meta WHERE key = ?').get(key) as
      | { value: string }
      | undefined;
    return row?.value;
  }

  private setMeta(key: string, value: string): void {
    this.db
      .prepare('INSERT OR REPLACE INTO store_meta (key, value) VALUES (?, ?)')
      .run(key, value);
  }

  /**
   * 单条 chunk 三表原子联动写入：
   * 关键修复：FTS5 虚拟表不支持普通列主键唯一约束，`INSERT OR REPLACE` 会产生幽灵重复行；
   * 因此写入前必须先按 id 显式 DELETE chunks_vec 与 chunks_fts，再 INSERT，保证三表 1:1 严格一致。
   */
  add(chunk: Chunk, embedding: number[]): void {
    if (embedding.length !== this.dimensions) {
      throw new Error(`向量维度错误：期望 ${this.dimensions} 维，实际收到 ${embedding.length} 维`);
    }

    const now = Date.now();
    const ftsText = buildFtsIndexText(chunk.text);

    this.db.prepare(`
      INSERT OR REPLACE INTO chunks
        (id, text, source, chunk_index, section, start_line, end_line, embedding, model, updated_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `).run(
      chunk.id,
      chunk.text,
      chunk.source,
      chunk.index,
      chunk.section ?? null,
      chunk.startLine ?? null,
      chunk.endLine ?? null,
      JSON.stringify(embedding),
      this.embeddingModel,
      now,
    );

    this.db.prepare('DELETE FROM chunks_vec WHERE id = ?').run(chunk.id);
    this.db.prepare('INSERT INTO chunks_vec (id, embedding) VALUES (?, ?)')
      .run(chunk.id, Buffer.from(new Float32Array(embedding).buffer));

    this.db.prepare('DELETE FROM chunks_fts WHERE id = ?').run(chunk.id);
    this.db.prepare('INSERT INTO chunks_fts (id, text, source) VALUES (?, ?, ?)')
      .run(chunk.id, ftsText, chunk.source);
  }

  addBatch(items: Array<{ chunk: Chunk; embedding: number[] }>): void {
    const tx = this.db.transaction(() => {
      for (const { chunk, embedding } of items) this.add(chunk, embedding);
    });
    tx();
  }

  /**
   * 按文档来源（source）级联删除所有关联片段与元数据：
   * 保证文档被删除或内容缩短时，旧的尾部 chunk 在 chunks / chunks_vec / chunks_fts 三表中全部清除。
   */
  deleteBySource(source: string): number {
    const tx = this.db.transaction(() => {
      const ids = (
        this.db.prepare('SELECT id FROM chunks WHERE source = ?').all(source) as Array<{ id: string }>
      ).map(r => r.id);

      const delVec = this.db.prepare('DELETE FROM chunks_vec WHERE id = ?');
      for (const id of ids) {
        delVec.run(id);
      }

      this.db.prepare('DELETE FROM chunks_fts WHERE source = ?').run(source);
      this.db.prepare('DELETE FROM chunks WHERE source = ?').run(source);
      this.db.prepare('DELETE FROM documents WHERE source = ?').run(source);
      return ids.length;
    });
    return tx();
  }

  /**
   * 基于 SHA-256 Content-Hash 的增量文档同步状态机：
   * 1. 计算内容 Hash 与 documents 表比对，内容未变则直接跳过（零 Embedding API 消耗）；
   * 2. 内容新增或修改时，先在事务外完成异步分块与批量向量化，再在单个事务内
   *    “先删旧三表数据 → 写入新片段 → 更新 documents 状态”，确保并发读取永不看到半更新态。
   */
  async syncDocument(
    source: string,
    text: string,
    embedFn: EmbeddingFn,
  ): Promise<DocumentSyncResult> {
    const contentHash = sha256Text(text);
    const existing = this.db
      .prepare('SELECT content_hash, chunk_count FROM documents WHERE source = ?')
      .get(source) as { content_hash: string; chunk_count: number } | undefined;

    if (existing && existing.content_hash === contentHash) {
      return {
        source,
        status: 'unchanged',
        chunkCount: existing.chunk_count,
        contentHash,
      };
    }

    const chunks = chunkDocument(source, text);
    const embeddings =
      chunks.length > 0
        ? await embed(embedFn, chunks.map(c => c.text), {
            batchSize: this.batchSize,
            cacheKeyPrefix: `${this.embeddingModel}:${this.dimensions}`,
          })
        : [];

    const tx = this.db.transaction(() => {
      // 1. 清理该文档的旧片段（三表同步删除）
      const oldIds = (
        this.db.prepare('SELECT id FROM chunks WHERE source = ?').all(source) as Array<{ id: string }>
      ).map(r => r.id);
      const delVec = this.db.prepare('DELETE FROM chunks_vec WHERE id = ?');
      for (const id of oldIds) delVec.run(id);
      this.db.prepare('DELETE FROM chunks_fts WHERE source = ?').run(source);
      this.db.prepare('DELETE FROM chunks WHERE source = ?').run(source);

      // 2. 写入新片段
      for (let i = 0; i < chunks.length; i++) {
        this.add(chunks[i], embeddings[i]);
      }

      // 3. 记录最新文档指纹
      this.db.prepare(`
        INSERT OR REPLACE INTO documents (source, content_hash, chunk_count, updated_at)
        VALUES (?, ?, ?, ?)
      `).run(source, contentHash, chunks.length, Date.now());
    });

    tx();

    return {
      source,
      status: existing ? 'updated' : 'added',
      chunkCount: chunks.length,
      contentHash,
    };
  }

  /**
   * 增量同步整个文档目录（默认匹配 .md 文件）：
   * 自动处理新增、修改、跳过未变文件，并清理目录中已删除文件的孤儿索引。
   */
  async syncDirectory(docsDir: string, embedFn: EmbeddingFn): Promise<DirectorySyncSummary> {
    const summary: DirectorySyncSummary = {
      added: [],
      updated: [],
      unchanged: [],
      removed: [],
      totalChunks: 0,
    };

    const entries = await fs.readdir(docsDir, { withFileTypes: true });
    const mdFiles = entries
      .filter(e => e.isFile() && e.name.endsWith('.md'))
      .map(e => e.name)
      .sort();

    const activeSources = new Set<string>();
    for (const file of mdFiles) {
      const source = `${docsDir}/${file}`;
      activeSources.add(source);
      const text = await fs.readFile(join(docsDir, file), 'utf-8');
      const res = await this.syncDocument(source, text, embedFn);
      if (res.status === 'added') summary.added.push(source);
      else if (res.status === 'updated') summary.updated.push(source);
      else summary.unchanged.push(source);
    }

    // 清理已在 docsDir 中被删除的旧文档索引
    const prefix = `${docsDir}/`;
    for (const src of this.sources()) {
      if (src.startsWith(prefix) && !activeSources.has(src)) {
        this.deleteBySource(src);
        summary.removed.push(src);
      }
    }

    summary.totalChunks = this.size();
    return summary;
  }

  vectorSearch(queryEmbedding: number[], topK: number): Array<{ chunk: StoredChunk; score: number }> {
    if (topK <= 0) return [];
    const buf = Buffer.from(new Float32Array(queryEmbedding).buffer);
    const rows = this.db.prepare(`
      SELECT v.id, v.distance, c.text, c.source, c.chunk_index, c.section, c.start_line, c.end_line, c.embedding, c.updated_at
      FROM chunks_vec v
      JOIN chunks c ON c.id = v.id
      WHERE v.embedding MATCH ? AND k = ?
      ORDER BY v.distance
    `).all(buf, topK) as any[];

    return rows.map(r => {
      const embedding = JSON.parse(r.embedding) as number[];
      // 使用真实余弦相似度作为原始相关度（比 1 - L2 distance 更直观稳定，取值 [-1, 1]）
      const rawCos = cosineSimilarity(queryEmbedding, embedding);
      return {
        chunk: {
          id: r.id,
          text: r.text,
          source: r.source,
          index: r.chunk_index,
          section: r.section ?? undefined,
          startLine: r.start_line ?? undefined,
          endLine: r.end_line ?? undefined,
          tokenEstimate: Math.ceil(r.text.length / 4),
          embedding,
          addedAt: r.updated_at ?? 0,
        },
        score: rawCos,
      };
    });
  }

  keywordSearch(query: string, topK: number): Array<{ chunk: StoredChunk; score: number }> {
    if (topK <= 0) return [];
    const safeQuery = buildSafeFtsQuery(query);
    if (!safeQuery) return [];

    const rows = this.db.prepare(`
      SELECT f.id, bm25(chunks_fts) AS rank, c.text, c.source, c.chunk_index, c.section, c.start_line, c.end_line, c.embedding, c.updated_at
      FROM chunks_fts f
      JOIN chunks c ON c.id = f.id
      WHERE chunks_fts MATCH ?
      ORDER BY rank
      LIMIT ?
    `).all(safeQuery, topK) as any[];

    return rows.map(r => ({
      chunk: {
        id: r.id,
        text: r.text,
        source: r.source,
        index: r.chunk_index,
        section: r.section ?? undefined,
        startLine: r.start_line ?? undefined,
        endLine: r.end_line ?? undefined,
        tokenEstimate: Math.ceil(r.text.length / 4),
        embedding: JSON.parse(r.embedding),
        addedAt: r.updated_at ?? 0,
      },
      // SQLite FTS5 bm25() 返回负值（越小越相关），映射为 (0, 1] 区间
      score: r.rank < 0 ? -r.rank / (1 - r.rank) : 1 / (1 + r.rank),
    }));
  }

  size(): number {
    return (this.db.prepare('SELECT COUNT(*) as n FROM chunks').get() as any).n;
  }

  tableCounts(): { chunks: number; vec: number; fts: number; documents: number } {
    const countOf = (table: string) =>
      (this.db.prepare(`SELECT COUNT(*) as n FROM ${table}`).get() as any).n as number;
    return {
      chunks: countOf('chunks'),
      vec: countOf('chunks_vec'),
      fts: countOf('chunks_fts'),
      documents: countOf('documents'),
    };
  }

  clear(): void {
    this.db.exec('DELETE FROM chunks; DELETE FROM chunks_vec; DELETE FROM chunks_fts; DELETE FROM documents;');
  }

  sources(): string[] {
    return (this.db.prepare('SELECT DISTINCT source FROM chunks').all() as any[]).map(r => r.source);
  }

  close(): void {
    this.db.close();
  }

  /**
   * 生产级混合检索管道：
   * 1. 双路召回：sqlite-vec 语义向量检索 + FTS5 安全关键词检索；
   * 2. RRF（Reciprocal Rank Fusion）倒数排序融合：对两路分数量纲不敏感，取代易失真的 Min-Max 归一化；
   * 3. 相关性底线过滤（Score Floor）：过滤既无关键词命中又低于最低向量相似度的噪声；
   * 4. 可选 Reranker 精排 + MMR 多样性去重。
   */
  async hybridSearch(
    embedFn: EmbeddingFn,
    query: string,
    topK: number = 5,
    options: HybridSearchOptions = {},
  ): Promise<SearchResult[]> {
    const total = this.size();
    if (total === 0 || topK <= 0) return [];

    const candidateCount = Math.min(Math.max(topK * 4, 12), total);
    const rrfK = options.rrfK ?? DEFAULT_RRF_K;
    const vectorWeight = options.vectorWeight ?? 1.0;
    const keywordWeight = options.keywordWeight ?? 1.0;
    const minVectorScore = options.minVectorScore ?? DEFAULT_MIN_VECTOR_SCORE;

    const [queryVec] = await embed(embedFn, [query], {
      batchSize: this.batchSize,
      cacheKeyPrefix: `${this.embeddingModel}:${this.dimensions}`,
    });

    // 路径 1: sqlite-vec 向量召回
    const vectorResults = this.vectorSearch(queryVec, candidateCount);
    // 路径 2: FTS5 安全关键词召回
    const keywordResults = this.keywordSearch(query, candidateCount);

    // RRF 融合：score(d) = Σ w_r / (k + rank_r(d))
    const candidates = new Map<string, SearchResult>();
    const maxRrfTheoretical = (vectorWeight + keywordWeight) / (rrfK + 1);

    for (let i = 0; i < vectorResults.length; i++) {
      const { chunk, score: rawVecScore } = vectorResults[i];
      const rrfContrib = vectorWeight / (rrfK + i + 1);
      candidates.set(chunk.id, {
        chunk,
        score: rrfContrib / maxRrfTheoretical,
        vectorScore: rawVecScore,
        keywordScore: 0,
      });
    }

    for (let i = 0; i < keywordResults.length; i++) {
      const { chunk, score: rawKwScore } = keywordResults[i];
      const rrfContrib = keywordWeight / (rrfK + i + 1);
      const existing = candidates.get(chunk.id);
      if (existing) {
        existing.keywordScore = rawKwScore;
        existing.score += rrfContrib / maxRrfTheoretical;
      } else {
        candidates.set(chunk.id, {
          chunk,
          score: rrfContrib / maxRrfTheoretical,
          vectorScore: 0,
          keywordScore: rawKwScore,
        });
      }
    }

    // Score Floor 过滤：剔除“零关键词命中 + 原始语义相似度过低”的无关片段
    let filtered = [...candidates.values()].filter(
      item => item.keywordScore > 0 || item.vectorScore >= minVectorScore,
    );

    filtered.sort((a, b) => b.score - a.score);

    // 可选精排器（如 gte-rerank）
    if (options.reranker && filtered.length > 0) {
      filtered = await options.reranker(query, filtered);
    }

    // MMR 去重，避免返回高度雷同的相邻片段
    return mmrSelect(filtered, topK);
  }
}
