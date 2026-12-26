import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ModelMessage } from 'ai';
import { MockLanguageModelV3, simulateReadableStream } from 'ai/test';
import { agentLoop } from '../src/agent/loop.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { allTools, weatherTool } from '../src/tools/index.js';
import { MockMCPClient } from '../src/tools/mcp-client.js';
import { createToolSearchTool } from '../src/tools/tool-search.js';
import { ChannelGateway } from '../src/channels/gateway.js';
import type { ChannelDefinition, IncomingMessage, OutgoingMessage } from '../src/channels/types.js';
import { SubAgentRegistry } from '../src/agents/registry.js';
import { createSpawnTool } from '../src/tools/spawn-tools.js';
import { createScriptedModel } from './helpers/scripted-model.js';

function withTempDir<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'super-agent-concurrency-'));
  return fn(dir).finally(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function buildUsage() {
  return {
    inputTokens: { total: 30, noCache: 30, cacheRead: 0, cacheWrite: 0 },
    outputTokens: { total: 15, text: 15, reasoning: 0 },
  };
}

describe('多会话并发状态隔离与串行队列压测 (Step 2)', () => {
  it('5 个并发会话同时运行：死循环熔断、角色切换与 tool_search 解锁彼此完全零干扰', async () => {
    const catalog = new ToolRegistry();
    catalog.register(...allTools);
    catalog.register(createToolSearchTool());
    await catalog.registerMCPServer('github', new MockMCPClient());

    const scopeLoop = catalog.createScope({ sessionId: 's1-loop', role: 'owner' });
    const scopeGuest = catalog.createScope({ sessionId: 's2-guest', role: 'guest' });
    const scopeMcp = catalog.createScope({ sessionId: 's3-mcp', role: 'owner' });
    const scopeNormal1 = catalog.createScope({ sessionId: 's4-normal', role: 'owner' });
    const scopeNormal2 = catalog.createScope({ sessionId: 's5-normal', role: 'owner' });

    // s1 连续死循环调用 get_weather
    const loopModel = createScriptedModel(
      Array.from({ length: 12 }, () => ({
        type: 'tool-calls' as const,
        calls: [{ toolName: 'get_weather', args: { city: '北京' } }],
      })),
    );

    // s2 切换为 guest 角色，验证看不到 bash
    const guestModel = createScriptedModel([
      (options) => {
        const exposed = (options.tools || []).map((t: any) => t.name);
        assert.ok(!exposed.includes('bash'), 'guest 会话绝不能暴露 bash');
        assert.ok(!exposed.includes('write_file'), 'guest 会话绝不能暴露 write_file');
        return { type: 'text', text: 'guest 安全返回' };
      },
    ]);

    // s3 通过 tool_search 解锁 mcp__github__list_issues 并调用
    const mcpModel = createScriptedModel([
      {
        type: 'tool-calls',
        calls: [{ toolName: 'tool_search', args: { query: 'mcp__github__list_issues' } }],
      },
      (options) => {
        const exposed = (options.tools || []).map((t: any) => t.name);
        assert.ok(
          exposed.includes('mcp__github__list_issues'),
          's3 解锁后下一步应能看到 mcp__github__list_issues',
        );
        return {
          type: 'tool-calls',
          calls: [{ toolName: 'mcp__github__list_issues', args: { owner: 'vercel', repo: 'ai' } }],
        };
      },
      { type: 'text', text: 'GitHub Issues 查询完毕' },
    ]);

    // s4、s5 同样调 get_weather('北京') —— 若与 s1 共享全局 LoopDetector 就会被误伤熔断！
    const makeNormalModel = (label: string) =>
      createScriptedModel([
        (options) => {
          const exposed = (options.tools || []).map((t: any) => t.name);
          assert.ok(exposed.includes('bash'), `${label} 作为 owner 应始终保有 bash 权限`);
          assert.ok(
            !exposed.includes('mcp__github__list_issues'),
            `${label} 不应被 s3 的 tool_search 污染解锁列表`,
          );
          return {
            type: 'tool-calls',
            calls: [{ toolName: 'get_weather', args: { city: '北京' } }],
          };
        },
        { type: 'text', text: `${label} 正常完成` },
      ]);

    const m1: ModelMessage[] = [{ role: 'user', content: 'loop' }];
    const m2: ModelMessage[] = [{ role: 'user', content: 'guest' }];
    const m3: ModelMessage[] = [{ role: 'user', content: 'mcp' }];
    const m4: ModelMessage[] = [{ role: 'user', content: 'normal-1' }];
    const m5: ModelMessage[] = [{ role: 'user', content: 'normal-2' }];

    await Promise.all([
      agentLoop(loopModel, scopeLoop, m1, 'sys', { silent: true, maxSteps: 15 }),
      agentLoop(guestModel, scopeGuest, m2, 'sys', { silent: true }),
      agentLoop(mcpModel, scopeMcp, m3, 'sys', { silent: true }),
      agentLoop(makeNormalModel('s4'), scopeNormal1, m4, 'sys', { silent: true }),
      agentLoop(makeNormalModel('s5'), scopeNormal2, m5, 'sys', { silent: true }),
    ]);

    // s1 被熔断停止（未耗尽 12 步）
    assert.ok(loopModel.doStreamCalls.length < 12);
    // s3 成功解锁，而 s4、s5 与底层 catalog 均未被污染
    assert.ok(scopeMcp.getActiveTools().some(t => t.name === 'mcp__github__list_issues'));
    assert.ok(!scopeNormal1.getActiveTools().some(t => t.name === 'mcp__github__list_issues'));
    assert.ok(!scopeNormal2.getActiveTools().some(t => t.name === 'mcp__github__list_issues'));
    assert.ok(!catalog.createScope().getActiveTools().some(t => t.name === 'mcp__github__list_issues'));
  });

  it('ChannelGateway 保证同用户并发消息严格 FIFO 串行、跨用户并行、messageId 幂等去重且重启可恢复', async () => {
    await withTempDir(async (tmpDir) => {
      const catalog = new ToolRegistry();
      let slowToolEntered = 0;

      catalog.register({
        name: 'slow_lookup',
        description: '模拟慢速 I/O 查询',
        parameters: { type: 'object', properties: { q: { type: 'string' } }, required: ['q'] },
        isConcurrencySafe: true,
        isReadOnly: true,
        execute: async ({ q }: { q: string }) => {
          slowToolEntered++;
          await sleep(80);
          return `查询结果:${q}`;
        },
      });

      // 根据对话最后一条消息动态响应的并发测试模型
      const model = new MockLanguageModelV3({
        provider: 'gateway-test',
        modelId: 'mock-model',
        doStream: async (options) => {
          const lastMsg = options.prompt[options.prompt.length - 1];
          const rawText = JSON.stringify(lastMsg);

          // 若刚拿到 tool-result，输出最终回复
          if (lastMsg.role === 'tool') {
            const chunks: any[] = [
              { type: 'stream-start', warnings: [] },
              { type: 'text-start', id: 't1' },
              { type: 'text-delta', id: 't1', delta: '慢查询完成' },
              { type: 'text-end', id: 't1' },
              { type: 'finish', finishReason: { unified: 'stop', raw: undefined }, usage: buildUsage() },
            ];
            return { stream: simulateReadableStream({ chunks, initialDelayInMs: null, chunkDelayInMs: null }) };
          }

          if (rawText.includes('ALICE_FIRST')) {
            const argsJson = JSON.stringify({ q: 'first' });
            const chunks: any[] = [
              { type: 'stream-start', warnings: [] },
              { type: 'tool-input-start', id: 'c1', toolName: 'slow_lookup' },
              { type: 'tool-input-delta', id: 'c1', delta: argsJson },
              { type: 'tool-input-end', id: 'c1' },
              { type: 'tool-call', toolCallId: 'c1', toolName: 'slow_lookup', input: argsJson },
              { type: 'finish', finishReason: { unified: 'tool-calls', raw: undefined }, usage: buildUsage() },
            ];
            return { stream: simulateReadableStream({ chunks, initialDelayInMs: null, chunkDelayInMs: null }) };
          }

          const reply = rawText.includes('ALICE_SECOND') ? 'Alice第二条已收到' : 'Bob快速回复';
          const chunks: any[] = [
            { type: 'stream-start', warnings: [] },
            { type: 'text-start', id: 't2' },
            { type: 'text-delta', id: 't2', delta: reply },
            { type: 'text-end', id: 't2' },
            { type: 'finish', finishReason: { unified: 'stop', raw: undefined }, usage: buildUsage() },
          ];
          return { stream: simulateReadableStream({ chunks, initialDelayInMs: null, chunkDelayInMs: null }) };
        },
      });

      const sentReplies: Array<{ to: string; text: string; at: number }> = [];
      const mockChannel: ChannelDefinition = {
        name: 'feishu',
        description: '测试飞书通道',
        start: () => {},
        stop: () => {},
        send: async (msg: OutgoingMessage) => {
          sentReplies.push({ to: msg.recipientId, text: msg.text, at: Date.now() });
        },
      };

      const gateway = new ChannelGateway({
        model,
        registry: catalog,
        baseDir: tmpDir,
        silent: true,
        buildSystem: () => '网关测试助手',
      });
      gateway.register(mockChannel);

      const aliceMsg1: IncomingMessage = {
        messageId: 'om_alice_001',
        channelId: 'oc_chat_1',
        senderId: 'ou_alice',
        senderName: 'Alice',
        text: 'ALICE_FIRST',
      };
      const aliceMsg2: IncomingMessage = {
        messageId: 'om_alice_002',
        channelId: 'oc_chat_1',
        senderId: 'ou_alice',
        senderName: 'Alice',
        text: 'ALICE_SECOND',
      };
      const bobMsg: IncomingMessage = {
        messageId: 'om_bob_001',
        channelId: 'oc_chat_2',
        senderId: 'ou_bob',
        senderName: 'Bob',
        text: 'BOB_FAST',
      };

      // 同时并发投递：Alice 连发两条 + Alice 第一条的重复重推 + Bob 一条快消息
      const [r1, rDup, r2, rBob] = await Promise.all([
        gateway.dispatchMessage('feishu', aliceMsg1),
        gateway.dispatchMessage('feishu', aliceMsg1), // 相同 messageId 重推！
        gateway.dispatchMessage('feishu', aliceMsg2),
        gateway.dispatchMessage('feishu', bobMsg),
      ]);

      assert.equal(r1, true);
      assert.equal(rDup, false, '相同 messageId 的重推消息必须被幂等丢弃');
      assert.equal(r2, true);
      assert.equal(rBob, true);
      assert.equal(slowToolEntered, 1, '去重后慢工具只应执行 1 次');

      // 验证 Bob 没有被 Alice 的 80ms 慢工具阻塞（Bob 的回复先于 Alice 的回复到达）
      const bobReply = sentReplies.find(r => r.to === 'ou_bob')!;
      const aliceReplies = sentReplies.filter(r => r.to === 'ou_alice');
      assert.equal(aliceReplies.length, 2);
      assert.ok(bobReply.at <= aliceReplies[0].at, '不同用户的会话应并行执行互不阻塞');
      assert.deepEqual(
        aliceReplies.map(r => r.text),
        ['慢查询完成', 'Alice第二条已收到'],
        '同一用户的并发消息必须严格 FIFO 顺序完成',
      );

      // 验证 Alice 会话消息序列结构无交错且队列锁已释放干净
      assert.equal(gateway.getSessionManager().activeQueueCount, 0);
      const aliceSession = gateway.getSessionManager().get('feishu:oc_chat_1:ou_alice')!;
      assert.deepEqual(
        aliceSession.messages.map(m => m.role),
        ['user', 'assistant', 'tool', 'assistant', 'user', 'assistant'],
      );

      // 模拟网关重启：新建 Gateway 实例指向同一持久化目录，验证会话历史无损恢复
      const restartedGateway = new ChannelGateway({
        model,
        registry: catalog,
        baseDir: tmpDir,
        silent: true,
        buildSystem: () => '网关测试助手',
      });
      const restoredSession = restartedGateway
        .getSessionManager()
        .getOrCreate('feishu:oc_chat_1:ou_alice');
      assert.equal(restoredSession.messages.length, 6, '重启后应从 JSONL 完整恢复 6 条历史消息');
    });
  });

  it('Sub-Agent 严格继承父会话的角色权限（防止提权）并支持父级 AbortSignal 级联取消', async () => {
    const catalog = new ToolRegistry();
    catalog.register(...allTools);

    const agentRegistry = new SubAgentRegistry({
      maxSpawnDepth: 1,
      maxConcurrent: 2,
      defaultTimeout: 5000,
    });

    let childSawBash = false;
    const model = new MockLanguageModelV3({
      provider: 'sub-sec-test',
      modelId: 'mock-model',
      doStream: async (options) => {
        const toolNames = (options.tools || []).map((t: any) => t.name);
        // 判断当前调用是不是子 Agent（子 Agent 的工具集中不含 spawn_agent）
        const isChild = !toolNames.includes('spawn_agent');
        if (isChild) {
          childSawBash = toolNames.includes('bash');
          // 模拟一个慢速流，等待父级触发取消
          await new Promise<void>((_resolve, reject) => {
            options.abortSignal?.addEventListener('abort', () => {
              reject(new DOMException('Aborted', 'AbortError'));
            });
          });
        }

        const argsJson = JSON.stringify({ task: '尝试在子 Agent 中检查 bash 并长时间等待' });
        const chunks: any[] = [
          { type: 'stream-start', warnings: [] },
          { type: 'tool-input-start', id: 'sp-1', toolName: 'spawn_agent' },
          { type: 'tool-input-delta', id: 'sp-1', delta: argsJson },
          { type: 'tool-input-end', id: 'sp-1' },
          { type: 'tool-call', toolCallId: 'sp-1', toolName: 'spawn_agent', input: argsJson },
          { type: 'finish', finishReason: { unified: 'tool-calls', raw: undefined }, usage: buildUsage() },
        ];
        return { stream: simulateReadableStream({ chunks, initialDelayInMs: null, chunkDelayInMs: null }) };
      },
    });

    catalog.register(
      createSpawnTool(agentRegistry, () => ({
        model,
        registry: catalog.createScope(),
        agentRegistry,
        buildSystem: () => '主控系统提示',
        currentDepth: 0,
        silent: true,
      })),
    );

    // 父会话角色为 collaborator（禁止使用 bash）
    const collaboratorScope = catalog.createScope({
      sessionId: 'collab-session',
      role: 'collaborator',
    });

    const parentAbort = new AbortController();
    setTimeout(() => parentAbort.abort(), 40);

    const messages: ModelMessage[] = [{ role: 'user', content: '派子 Agent 执行任务' }];
    await assert.rejects(
      () =>
        agentLoop(model, collaboratorScope, messages, 'sys', {
          signal: parentAbort.signal,
          silent: true,
        }),
      (err: any) => err?.name === 'AbortError' || parentAbort.signal.aborted,
    );

    assert.equal(childSawBash, false, 'collaborator 派生的子 Agent 绝不能提权获得 bash 工具');
    const runs = agentRegistry.getAllRuns();
    assert.equal(runs.length, 1);
    assert.equal(runs[0].status, 'error');
    assert.equal(runs[0].error, '父任务已取消');
  });
});
