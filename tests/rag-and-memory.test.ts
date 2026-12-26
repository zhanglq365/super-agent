import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import { join } from 'node:path';
import {
  SqliteVectorStore,
  buildSafeFtsQuery,
} from '../src/rag/sqlite-store.js';
import { KnowledgeBase } from '../src/rag/knowledge-base.js';
import {
  clearEmbedCache,
  createDashScopeEmbedder,
  createMockEmbedder,
  embed,
} from '../src/rag/embedder.js';
import { createRagTools } from '../src/tools/rag-tools.js';
import { MemoryStore } from '../src/memory/store.js';
import { createMemoryTool } from '../src/tools/memory-tools.js';
import { ToolRegistry } from '../src/tools/registry.js';

async function withTempDir(fn: (dir: string) => Promise<void>) {
  const dir = await fs.mkdtemp(join(os.tmpdir(), 'super-agent-step5-'));
  try {
    await fn(dir);
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
}

test('RAG SHA-256 增量同步：跳过未变文档、缩短文档清理旧块且三表行数严格一致', async () => {
  await withTempDir(async (dir) => {
    clearEmbedCache();
    const dbPath = join(dir, 'rag.db');
    const store = new SqliteVectorStore(dbPath, { dimensions: 128, batchSize: 10 });

    let embedCallCount = 0;
    const baseEmbed = createMockEmbedder(128);
    const countingEmbed = async (texts: string[]) => {
      embedCallCount++;
      return baseEmbed(texts);
    };

    try {
      const longDoc = [
        '# 系统架构',
        '',
        'A'.repeat(900),
        '',
        '## 上下文压缩',
        '',
        'B'.repeat(900),
        '',
        '## 尾部章节',
        '',
        'C'.repeat(900),
      ].join('\n');

      // 1. 首次同步
      const r1 = await store.syncDocument('docs/arch.md', longDoc, countingEmbed);
      assert.equal(r1.status, 'added');
      assert.ok(r1.chunkCount >= 3, `长文档应切出多个片段，实际 ${r1.chunkCount}`);
      const c1 = store.tableCounts();
      assert.equal(c1.chunks, r1.chunkCount);
      assert.equal(c1.vec, r1.chunkCount);
      assert.equal(c1.fts, r1.chunkCount);
      assert.equal(c1.documents, 1);

      // 2. 内容未变再次同步：零 Embedding 调用，无 FTS5 重复行
      const callsBefore = embedCallCount;
      const r2 = await store.syncDocument('docs/arch.md', longDoc, countingEmbed);
      assert.equal(r2.status, 'unchanged');
      assert.equal(embedCallCount, callsBefore, '内容未变时不应触发任何 Embedding 请求');
      const c2 = store.tableCounts();
      assert.equal(c2.fts, c2.chunks, 'FTS5 表不应产生重复行');

      // 3. 文档大幅缩短：旧的尾部 chunk 必须在三表中被原子清空
      const shortDoc = '# 系统架构\n\n仅保留单段落说明。';
      const r3 = await store.syncDocument('docs/arch.md', shortDoc, countingEmbed);
      assert.equal(r3.status, 'updated');
      assert.equal(r3.chunkCount, 1);
      const c3 = store.tableCounts();
      assert.deepEqual(c3, { chunks: 1, vec: 1, fts: 1, documents: 1 });

      // 4. 目录增量同步：删除文件后自动清理孤儿索引
      const docsDir = join(dir, 'docs');
      await fs.mkdir(docsDir, { recursive: true });
      await fs.writeFile(join(docsDir, 'a.md'), '# A\n\n文档 A 内容', 'utf-8');
      await fs.writeFile(join(docsDir, 'b.md'), '# B\n\n文档 B 内容', 'utf-8');

      const s1 = await store.syncDirectory(docsDir, countingEmbed);
      assert.equal(s1.added.length, 2);

      await fs.unlink(join(docsDir, 'b.md'));
      const s2 = await store.syncDirectory(docsDir, countingEmbed);
      assert.equal(s2.removed.length, 1);
      assert.equal(s2.unchanged.length, 1);
      const c4 = store.tableCounts();
      assert.equal(c4.chunks, c4.vec);
      assert.equal(c4.chunks, c4.fts);
    } finally {
      store.close();
    }
  });
});

test('FTS5 安全转义 + 中文 Bigram 检索 + RRF 融合 + Score Floor + Reranker + 引用溯源', async () => {
  await withTempDir(async (dir) => {
    clearEmbedCache();
    const dbPath = join(dir, 'hybrid.db');
    const store = new SqliteVectorStore(dbPath, { dimensions: 128 });
    const embedFn = createMockEmbedder(128);

    try {
      const doc = [
        '# 故障排查手册',
        '',
        '当接口返回错误码 ERR_RATE_LIMIT_429 时，系统会自动启动指数退避重试机制。',
        '',
        '## 上下文守卫',
        '',
        '上下文水位线守卫会在低水位保护前缀缓存，高水位触发协议安全的摘要折叠。',
      ].join('\n');

      await store.syncDocument('docs/ops.md', doc, embedFn);

      // 1. 特殊符号与 FTS5 保留字查询绝不崩溃
      const trickyQueries = [
        'ERR_RATE_LIMIT_429 "quoted" -dash :colon *star ?question AND OR NOT',
        '???"""---:::',
        '上下文水位线守卫怎么工作？',
      ];
      for (const q of trickyQueries) {
        const res = await store.hybridSearch(embedFn, q, 3);
        assert.ok(Array.isArray(res));
      }
      assert.equal(buildSafeFtsQuery('???"""---:::'), '');

      // 2. 精确错误码与无空格中文查询均能命中
      const errHits = await store.hybridSearch(embedFn, 'ERR_RATE_LIMIT_429 怎么办?', 3);
      assert.ok(errHits.length > 0);
      assert.match(errHits[0].chunk.text, /ERR_RATE_LIMIT_429/);

      const zhHits = await store.hybridSearch(embedFn, '水位线守卫前缀缓存', 3);
      assert.ok(zhHits.length > 0);
      assert.match(zhHits[0].chunk.text, /水位线守卫/);
      assert.equal(zhHits[0].chunk.section, '上下文守卫');
      assert.ok((zhHits[0].chunk.startLine ?? 0) >= 5);

      // 3. Score Floor：无关查询配合较高向量门槛时返回空（防幻觉）
      const irrelevant = await store.hybridSearch(embedFn, 'zzzzqqqqwwww', 3, {
        minVectorScore: 0.9,
      });
      assert.equal(irrelevant.length, 0);

      // 4. 可选 Reranker 精排钩子生效
      let rerankCalled = false;
      const reranked = await store.hybridSearch(embedFn, '错误码 守卫', 2, {
        reranker: async (_q, items) => {
          rerankCalled = true;
          return [...items].reverse();
        },
      });
      assert.equal(rerankCalled, true);
      assert.ok(reranked.length > 0);

      // 5. rag_search 工具输出带章节和行号的 Grounded Citation
      const [, ragSearch] = createRagTools(store, embedFn);
      const output = String(await ragSearch.execute({ query: '水位线守卫' }));
      assert.match(output, /\[docs\/ops\.md#上下文守卫:L\d+-L\d+\]/);
    } finally {
      store.close();
    }
  });
});

test('Embedder 自动分批（10条/批）、429 退避重试与向量库维度一致性校验', async () => {
  await withTempDir(async (dir) => {
    clearEmbedCache();

    // 1. DashScope Embedder 分批 + 429 自动重试
    const batchSizes: number[] = [];
    let attempt = 0;
    const dashEmbed = createDashScopeEmbedder('test-key', {
      dimensions: 64,
      batchSize: 10,
      maxRetries: 2,
      baseDelayMs: 10,
      fetchImpl: async (_url, init) => {
        attempt++;
        const body = JSON.parse(String(init?.body));
        if (attempt === 1) {
          return new Response('rate limited', { status: 429 });
        }
        batchSizes.push(body.input.length);
        return new Response(
          JSON.stringify({
            data: body.input.map(() => ({ embedding: new Array(64).fill(0.1) })),
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        );
      },
    });

    const texts = Array.from({ length: 25 }, (_, i) => `item-${i}`);
    const vecs = await embed(dashEmbed, texts, { batchSize: 10, baseDelayMs: 10 });
    assert.equal(vecs.length, 25);
    assert.equal(vecs[0].length, 64);
    assert.deepEqual(batchSizes, [10, 10, 5]);

    // 2. 打开已有数据库但配置维度不一致时直接报错
    const dbPath = join(dir, 'dims.db');
    const s1 = new SqliteVectorStore(dbPath, { dimensions: 64 });
    s1.close();

    assert.throws(
      () => new SqliteVectorStore(dbPath, { dimensions: 128 }),
      /向量库维度不匹配/,
    );
  });
});

test('分层长期记忆隔离：全局共享（project/reference）与用户私有（user/feedback）互不泄漏', async () => {
  await withTempDir(async (dir) => {
    const store = new MemoryStore(dir);
    store.init();

    // 用户 alice 保存全局项目知识 + 个人偏好
    store.save(
      {
        name: 'deploy-branch',
        description: '项目主干分支约定',
        type: 'project',
        content: '生产发布统一从 release 分支切出。',
      },
      { userId: 'alice' },
    );
    store.save(
      {
        name: 'reply-style',
        description: 'Alice 偏好简洁回复',
        type: 'user',
        content: 'Alice 希望回答控制在 3 点以内。',
      },
      { userId: 'alice' },
    );

    // 用户 bob 保存自己的私有反馈
    store.save(
      {
        name: 'sql-style',
        description: 'Bob 偏好显式字段名',
        type: 'feedback',
        content: 'Bob 禁止在 SQL 示例里写 SELECT *。',
      },
      { userId: 'bob' },
    );

    // alice 可见：全局 + alice 私有，绝对不可见 bob 私有
    const aliceList = store.list({ userId: 'alice' }).map(e => e.name);
    assert.ok(aliceList.includes('deploy-branch'));
    assert.ok(aliceList.includes('reply-style'));
    assert.ok(!aliceList.includes('sql-style'), 'Alice 不应看到 Bob 的私有记忆');

    // bob 可见：全局 + bob 私有，绝对不可见 alice 私有
    const bobPrompt = store.buildPromptSection({ userId: 'bob' });
    assert.match(bobPrompt, /deploy-branch/);
    assert.match(bobPrompt, /sql-style/);
    assert.doesNotMatch(bobPrompt, /reply-style/);

    // 防跨用户文件名穿越
    assert.equal(store.loadFile('../users/alice/user_reply-style.md', { userId: 'bob' }), null);

    // 通过 ToolRegistry + sessionId 验证工具级自动作用域路由
    const registry = new ToolRegistry();
    registry.register(createMemoryTool(store));
    const aliceScope = registry.createScope({ sessionId: 'feishu:chat1:alice' });
    const bobScope = registry.createScope({ sessionId: 'feishu:chat1:bob' });

    const bobSearch = await bobScope.toAISDKFormat().memory.execute({
      action: 'search',
      query: 'Alice 简洁回复',
    });
    assert.doesNotMatch(bobSearch, /reply-style/);

    const aliceSearch = await aliceScope.toAISDKFormat().memory.execute({
      action: 'search',
      query: 'Alice 简洁回复',
    });
    assert.match(aliceSearch, /reply-style/);
  });
});

test('KnowledgeBase 深模块：绑定存储与向量器，支持增量同步、混合检索与 createRagTools(kb)', async () => {
  await withTempDir(async (dir) => {
    const kb = KnowledgeBase.create({
      dbPath: join(dir, 'kb.db'),
      dimensions: 128,
    });
    try {
      const sync1 = await kb.syncDocument(
        'guide.md',
        '# 部署手册\n\n生产环境必须配置 SUPER_AGENT_API_KEY 并开启 WAL 模式。\n',
      );
      assert.equal(sync1.status, 'added');
      assert.ok(kb.size() >= 1);
      assert.deepEqual(kb.sources(), ['guide.md']);

      const hits = await kb.search('SUPER_AGENT_API_KEY WAL', 3);
      assert.ok(hits.length >= 1);
      assert.match(hits[0].chunk.text, /SUPER_AGENT_API_KEY/);

      const [, ragSearch] = createRagTools(kb);
      const toolOut = await ragSearch.execute({ query: 'SUPER_AGENT_API_KEY', top_k: 2 });
      assert.match(String(toolOut), /guide\.md/);

      const removed = kb.deleteBySource('guide.md');
      assert.ok(removed >= 1);
      assert.equal(kb.size(), 0);
    } finally {
      kb.close();
    }
  });
});
