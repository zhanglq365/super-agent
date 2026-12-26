import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import { join } from 'node:path';
import { SuperAgentConfigSchema } from '../src/config/schema.js';
import { createAgentRuntime, extractLastAssistantText } from '../src/runtime/agent-runtime.js';
import { createScriptedModel } from './helpers/scripted-model.js';
import type { ChannelDefinition, OutgoingMessage } from '../src/channels/types.js';

async function withTempDir(fn: (dir: string) => Promise<void>) {
  const dir = await fs.mkdtemp(join(os.tmpdir(), 'super-agent-runtime-'));
  try {
    await fn(dir);
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
}

test('AgentRuntime：可在进程内独立实例化，统一收敛护栏、FinOps 限流、出站脱敏与优雅停机', async () => {
  await withTempDir(async (dir) => {
    const config = SuperAgentConfigSchema.parse({
      memory: { dataDir: dir },
      cron: { enabled: false, dataDir: dir },
      rag: { enabled: false, docsDir: join(dir, 'docs') },
      usage: { trackingFile: join(dir, 'usage', 'today.jsonl') },
      finops: {
        maxInputChars: 256,
        maxRequestsPerMinute: 2,
        redactOutput: true,
      },
      mcpServers: [],
      plugins: [],
    });

    const primaryModel = createScriptedModel(
      [
        { type: 'text', text: '收到！测试泄露 sk-1234567890abcdefghijklmn' },
        { type: 'text', text: '第二轮回答' },
      ],
      'primary-test',
    );

    const runtime = createAgentRuntime({
      config,
      model: primaryModel,
      baseDir: dir,
      dbPath: join(dir, 'knowledge.db'),
      traceDir: join(dir, 'traces'),
      skillsDir: dir,
      persistSessions: true,
      enableTrace: true,
      silent: true,
    });

    try {
      // 1. 正常 Turn：返回脱敏后的回复并写入 Trace 与 SessionStore
      const r1 = await runtime.runTurn({
        sessionId: 'rt-s1',
        input: '你好',
        channel: 'cli',
        silent: true,
      });
      assert.equal(r1.status, 'completed');
      assert.match(r1.replyText, /\[REDACTED\]/);
      assert.doesNotMatch(r1.replyText, /sk-1234567890/);
      assert.ok(r1.traceId);
      assert.equal(runtime.sessionManager.get('rt-s1')?.messages.length, 2);

      // 2. 入站护栏超长拦截（不消耗模型调用）
      const rejected = await runtime.runTurn({
        sessionId: 'rt-s1',
        input: 'x'.repeat(300),
        channel: 'cli',
        silent: true,
      });
      assert.equal(rejected.status, 'rejected');
      assert.match(rejected.error || '', /超过上限/);

      // 3. 第二次合法请求成功，第三次触发 RPM=2 限流
      const r2 = await runtime.runTurn({
        sessionId: 'rt-s1',
        input: '再来一句',
        channel: 'cli',
        silent: true,
      });
      assert.equal(r2.status, 'completed');
      assert.equal(r2.replyText, '第二轮回答');

      const limited = await runtime.runTurn({
        sessionId: 'rt-s1',
        input: '第三次触发限流',
        channel: 'cli',
        silent: true,
      });
      assert.equal(limited.status, 'rate_limited');
      assert.match(limited.error || '', /过于频繁/);
    } finally {
      // 幂等停机验证
      await runtime.shutdown();
      await runtime.shutdown();
    }
  });
});

test('AgentRuntime：ChannelGateway 与 runTurn 共享唯一 SessionManager 与模型降级能力', async () => {
  await withTempDir(async (dir) => {
    const config = SuperAgentConfigSchema.parse({
      memory: { dataDir: dir },
      cron: { enabled: false, dataDir: dir },
      rag: { enabled: false, docsDir: join(dir, 'docs') },
      usage: { trackingFile: join(dir, 'usage', 'today.jsonl') },
      mcpServers: [],
      plugins: [],
    });

    const primaryModel = createScriptedModel(
      [
        { type: 'error', error: new Error('503 Service Unavailable') },
        { type: 'error', error: new Error('503 Service Unavailable') },
        { type: 'error', error: new Error('503 Service Unavailable') },
        { type: 'error', error: new Error('503 Service Unavailable') },
      ],
      'primary-down',
    );
    const fallbackModel = createScriptedModel(
      [{ type: 'text', text: '备用模型已回复，密钥 sk-abcdef1234567890abcdef' }],
      'fallback-ok',
    );

    const runtime = createAgentRuntime({
      config,
      model: primaryModel,
      fallbackModel,
      baseDir: dir,
      dbPath: join(dir, 'knowledge.db'),
      traceDir: join(dir, 'traces'),
      skillsDir: dir,
      persistSessions: false,
      enableTrace: false,
      silent: true,
    });

    try {
      // 确认网关与 Runtime 共享同一个 SessionManager 实例
      assert.strictEqual(runtime.gateway.getSessionManager(), runtime.sessionManager);

      const sent: OutgoingMessage[] = [];
      const mockChannel: ChannelDefinition = {
        name: 'feishu',
        description: 'mock',
        start: () => {},
        stop: () => {},
        send: async (msg) => {
          sent.push(msg);
        },
      };
      runtime.gateway.register(mockChannel);

      const ok = await runtime.gateway.dispatchMessage('feishu', {
        messageId: 'm-1',
        channelId: 'c-1',
        senderId: 'u-1',
        senderName: 'Alice',
        text: '测试通道降级与脱敏',
      });

      assert.equal(ok, true);
      assert.equal(sent.length, 1);
      assert.match(sent[0].text, /备用模型已回复/);
      assert.match(sent[0].text, /\[REDACTED\]/);
      assert.doesNotMatch(sent[0].text, /sk-abcdef/);
    } finally {
      await runtime.shutdown();
    }
  });
});

test('extractLastAssistantText：兼容字符串与多段数组内容', () => {
  assert.equal(extractLastAssistantText([{ role: 'user', content: 'hi' }]), null);
  assert.equal(
    extractLastAssistantText([
      { role: 'user', content: 'hi' },
      { role: 'assistant', content: 'hello' },
    ]),
    'hello',
  );
  assert.equal(
    extractLastAssistantText([
      {
        role: 'assistant',
        content: [
          { type: 'text', text: 'part1-' },
          { type: 'text', text: 'part2' },
        ],
      },
    ]),
    'part1-part2',
  );
});

test('P0-3 容器持久化与生产 Fail-Fast：自动创建嵌套 dbPath 目录，生产缺模型 Key 拒绝启动', async () => {
  await withTempDir(async (dir) => {
    const nestedDb = join(dir, 'nested', '.data', 'knowledge.db');
    const cfg = SuperAgentConfigSchema.parse({
      memory: { dataDir: dir },
      cron: { enabled: false, dataDir: dir },
      rag: { enabled: true, docsDir: join(dir, 'docs'), dbPath: nestedDb },
      usage: { trackingFile: join(dir, 'usage', 'today.jsonl') },
      mcpServers: [],
      plugins: [],
    });

    // 默认 Schema dbPath 应指向可挂载的 .data/knowledge.db
    assert.equal(SuperAgentConfigSchema.parse({}).rag.dbPath, '.data/knowledge.db');

    // 自动创建嵌套目录并成功建库
    const runtime = createAgentRuntime({
      config: cfg,
      model: createScriptedModel([{ type: 'text', text: 'ok' }]),
      baseDir: dir,
      traceDir: join(dir, 'traces'),
      skillsDir: dir,
      silent: true,
    });
    await runtime.shutdown();
    const stat = await fs.stat(nestedDb);
    assert.ok(stat.isFile());

    // 生产模式且未配置模型 API Key 时必须 Fail-Fast，不得静默退化 MockModel
    const prevNodeEnv = process.env.NODE_ENV;
    process.env.NODE_ENV = 'production';
    try {
      assert.throws(
        () =>
          createAgentRuntime({
            config: cfg,
            baseDir: dir,
            traceDir: join(dir, 'traces'),
            skillsDir: dir,
            silent: true,
          }),
        /production mode without a configured model API key/i,
      );
    } finally {
      if (prevNodeEnv === undefined) delete process.env.NODE_ENV;
      else process.env.NODE_ENV = prevNodeEnv;
    }
  });
});
