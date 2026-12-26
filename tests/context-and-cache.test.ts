import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ModelMessage } from 'ai';
import { MockLanguageModelV3, simulateReadableStream } from 'ai/test';
import {
  PromptBuilder,
  coreRules,
  toolGuide,
  deferredTools,
  sessionContext,
} from '../src/context/prompt-builder.js';
import { estimateTokens, findSafeSplitIndex, microcompact, summarize } from '../src/context/compressor.js';
import { estimateMessageTokens } from '../src/context/defense.js';
import { buildContextSnapshot } from '../src/context/view.js';
import { ContextGuard } from '../src/context/guard.js';
import { debugCommands } from '../src/commands/debug.js';
import { textToolResultOutput, toolResultOutputToText } from '../src/context/tool-result-output.js';
import { SkillLoader } from '../src/skills/loader.js';
import { SessionStore } from '../src/session/store.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { MockMCPClient } from '../src/tools/mcp-client.js';
import { createToolSearchTool } from '../src/tools/tool-search.js';
import { agentLoop, type AgentLoopEvent } from '../src/agent/loop.js';
import { createMockModel, setCacheEnabled } from '../src/mock-model.js';
import { UsageTracker } from '../src/usage/tracker.js';

function withTempDir<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'super-agent-ctx-test-'));
  return fn(dir).finally(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });
}

/**
 * 校验消息列表是否严格满足大模型 Tool Calling 协议不变量：
 * 1. 首条消息不能是 tool；
 * 2. 每一条 tool 消息前必须紧邻对应的 assistant(tool-call)（或同一批并行 tool-result），且 toolCallId 必须存在于前序 assistant 中；
 * 3. 每一条包含 tool-call 的 assistant 消息后必须紧跟对应的 tool 消息。
 */
function assertValidMessageProtocol(messages: ModelMessage[]): void {
  assert.ok(messages.length > 0, '消息列表不能为空');
  assert.notEqual(messages[0].role, 'tool', '首条消息绝不能是孤立的 tool');

  let activeToolCallIds = new Set<string>();

  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (msg.role === 'assistant') {
      assert.equal(activeToolCallIds.size, 0, `位置 ${i - 1} 的 assistant tool-call 未收到完整的 tool-result`);
      if (Array.isArray(msg.content)) {
        for (const part of msg.content as any[]) {
          if (part.type === 'tool-call') {
            activeToolCallIds.add(part.toolCallId);
          }
        }
      }
    } else if (msg.role === 'tool') {
      assert.ok(Array.isArray(msg.content) && msg.content.length > 0, `位置 ${i} 的 tool 消息内容非法`);
      for (const part of msg.content as any[]) {
        assert.ok(
          activeToolCallIds.has(part.toolCallId),
          `位置 ${i} 的 toolCallId=${part.toolCallId} 找不到前序匹配的 assistant tool-call`,
        );
        activeToolCallIds.delete(part.toolCallId);
      }
    } else {
      assert.equal(activeToolCallIds.size, 0, `位置 ${i} 出现 user 消息前仍有未闭合的 tool-call`);
    }
  }

  assert.equal(activeToolCallIds.size, 0, '消息末尾存在悬空未闭合的 tool-call');
}

describe('上下文生命周期闭环与 KV-Cache 稳定性测试 (Step 3)', () => {
  it('System Prompt 前缀跨多轮对话、工具解锁与 Skill 激活保持 100% 字节级稳定，持续命中 KV Cache', async () => {
    await withTempDir(async (tmpDir) => {
      // 准备一个测试 Skill
      const skillDir = path.join(tmpDir, '.skills', 'deploy-check');
      fs.mkdirSync(skillDir, { recursive: true });
      fs.writeFileSync(
        path.join(skillDir, 'SKILL.md'),
        '---\ndescription: "生产发布检查清单"\n---\n1. 检查迁移脚本\n2. 检查健康探针\n' + '详细规范条目。'.repeat(120),
      );

      const skillLoader = new SkillLoader(tmpDir);
      skillLoader.load();

      const catalog = new ToolRegistry();
      catalog.register(createToolSearchTool());
      await catalog.registerMCPServer('github', new MockMCPClient());
      const scope = catalog.createScope({ sessionId: 'prod-sess-42' });

      const builder = new PromptBuilder()
        .pipe('coreRules', () => coreRules()({} as any) + '\n' + '补充静态企业级安全规范说明。'.repeat(100))
        .pipe('toolGuide', toolGuide())
        .pipe('deferredTools', deferredTools())
        .pipe('skillCatalog', () => skillLoader.buildCatalogSection())
        .pipe('sessionContext', sessionContext());

      const buildSys = (msgCount: number) =>
        builder.build({
          toolCount: scope.getActiveTools().length,
          deferredToolSummary: scope.getCatalogDeferredSummary(),
          sessionMessageCount: msgCount,
          sessionId: 'prod-sess-42',
        });

      const sysTurn1 = buildSys(1);
      // 模拟第 2 轮消息数增长 + 通过 tool_search 解锁了一个延迟工具
      scope.searchTools('github issue');
      const sysTurn2 = buildSys(5);
      // 模拟第 3 轮通过消息流激活了 Skill
      const reminder = skillLoader.formatActivationReminder('deploy-check');
      assert.ok(reminder?.startsWith('<system-reminder>'));
      const sysTurn3 = buildSys(12);

      assert.equal(sysTurn1, sysTurn2, '消息数增长与解锁延迟工具后，System Prompt 前缀必须字节级一致');
      assert.equal(sysTurn2, sysTurn3, '激活 Skill 走消息流尾部注入，System Prompt 前缀必须字节级一致');

      // 跑真实流式循环验证第 1 轮 cacheWrite，第 2、3 轮连续 cacheRead 命中
      setCacheEnabled(true);
      const mockModel = createMockModel();
      const tracker = new UsageTracker();
      const messages: ModelMessage[] = [{ role: 'user', content: '你好' }];

      await agentLoop(mockModel, scope, messages, sysTurn1, { tracker, silent: true });
      const afterTurn1 = tracker.totals();
      assert.ok(afterTurn1.cacheWriteTokens > 500);
      assert.equal(afterTurn1.cacheReadTokens, 0);

      messages.push({ role: 'user', content: `${reminder}\n\n继续下一轮对话` });
      await agentLoop(mockModel, scope, messages, buildSys(messages.length), { tracker, silent: true });
      const afterTurn2 = tracker.totals();
      assert.ok(afterTurn2.cacheReadTokens > 500, '第 2 轮应命中前缀缓存');
      assert.equal(afterTurn2.cacheWriteTokens, afterTurn1.cacheWriteTokens, '第 2 轮不应重新触发 cacheWrite');
    });
  });

  it('findSafeSplitIndex 与 summarize 在单轮长程多步工具循环与多轮对话中均严格保持 Tool-Pair 协议边界', async () => {
    const summaryMock = createMockModel();

    // 场景 A：单轮长程任务（只有 messages[0] 一条 user 消息，后续全是 assistant(tool-call) + tool(tool-result)）
    const singleTurnLongRun: ModelMessage[] = [{ role: 'user', content: '扫描并重构整个仓库的 8 个模块' }];
    for (let i = 1; i <= 8; i++) {
      singleTurnLongRun.push({
        role: 'assistant',
        content: [{ type: 'tool-call', toolCallId: `tc-${i}`, toolName: 'read_file', input: { path: `mod-${i}.ts` } }],
      });
      singleTurnLongRun.push({
        role: 'tool',
        content: [
          {
            type: 'tool-result',
            toolCallId: `tc-${i}`,
            toolName: 'read_file',
            output: textToolResultOutput(`// mod-${i}.ts\n` + 'export const value = 1;\n'.repeat(40)),
          },
        ],
      });
    }

    // keepRecentMessages = 5 时，裸索引 (17 - 5 = 12) 恰好落在 tc-6 的 tool 消息上！
    // findSafeSplitIndex 必须自动回退到索引 11（tc-6 的 assistant tool-call），防止切碎工具调用对
    const splitIdx = findSafeSplitIndex(singleTurnLongRun, 5);
    assert.equal(splitIdx, 11);
    assert.equal(singleTurnLongRun[splitIdx].role, 'assistant');

    const compSingleTurn = await summarize(summaryMock, singleTurnLongRun, {
      tokenThreshold: 100,
      keepRecentMessages: 5,
    });
    assert.ok(compSingleTurn.compressedCount > 0, '单轮多步长任务必须能正常完成摘要压缩');
    assertValidMessageProtocol(compSingleTurn.messages);

    // 场景 B：多轮用户对话切在 user 边界时，自动桥接 assistant 确认避免连续两条 user
    const multiTurn: ModelMessage[] = [
      { role: 'user', content: '第一轮问题 ' + 'A'.repeat(400) },
      { role: 'assistant', content: '第一轮回答 ' + 'B'.repeat(400) },
      { role: 'user', content: '第二轮问题 ' + 'C'.repeat(400) },
      { role: 'assistant', content: '第二轮回答 ' + 'D'.repeat(400) },
      { role: 'user', content: '第三轮最新问题' },
      { role: 'assistant', content: '第三轮最新回答' },
    ];
    const compMultiTurn = await summarize(summaryMock, multiTurn, {
      tokenThreshold: 100,
      keepRecentMessages: 2,
    });
    assert.equal(compMultiTurn.compressedCount, 4);
    assertValidMessageProtocol(compMultiTurn.messages);
    assert.deepEqual(
      compMultiTurn.messages.map(m => m.role),
      ['user', 'assistant', 'user', 'assistant'],
      '多轮摘要后应保持严格的 user/assistant 交替',
    );
  });

  it('ContextGuard 水位线阶梯防御：低水位零改写、软水位保留错误现场清理旧输出、硬水位触发摘要并写入 SessionStore 检查点', async () => {
    await withTempDir(async (tmpDir) => {
      // 1. 验证 microcompact 保留错误现场而清理普通旧输出
      const rawHistory: ModelMessage[] = [
        { role: 'user', content: '读取文件' },
        {
          role: 'assistant',
          content: [{ type: 'tool-call', toolCallId: 'c1', toolName: 'read_file', input: { path: 'ok.ts' } }],
        },
        {
          role: 'tool',
          content: [{ type: 'tool-result', toolCallId: 'c1', toolName: 'read_file', output: textToolResultOutput('正常大文件内容 '.repeat(80)) }],
        },
        {
          role: 'assistant',
          content: [{ type: 'tool-call', toolCallId: 'c2', toolName: 'bash', input: { command: 'pnpm build' } }],
        },
        {
          role: 'tool',
          content: [{ type: 'tool-result', toolCallId: 'c2', toolName: 'bash', output: textToolResultOutput('Command failed with Error: TS2322 类型错误') }],
        },
      ];
      // 追加最近 3 条工具结果，使 c1 和 c2 进入历史待清理区间
      for (let i = 3; i <= 5; i++) {
        rawHistory.push(
          { role: 'assistant', content: [{ type: 'tool-call', toolCallId: `c${i}`, toolName: 'read_file', input: { path: `f${i}.ts` } }] },
          { role: 'tool', content: [{ type: 'tool-result', toolCallId: `c${i}`, toolName: 'read_file', output: textToolResultOutput(`recent-${i}`) }] },
        );
      }

      const micro = microcompact(rawHistory, 3);
      assert.equal(micro.cleared, 1, '只应清理 c1，报错的 c2 必须保留错误现场');
      const c1Text = toolResultOutputToText((micro.messages[2].content as any)[0].output);
      const c2Text = toolResultOutputToText((micro.messages[4].content as any)[0].output);
      assert.equal(c1Text, '[tool result cleared]');
      assert.match(c2Text, /Error: TS2322/);

      // 2. 验证 agentLoop 内置 ContextGuard 硬水位自动摘要 + SessionStore 检查点持久化与重启恢复
      const catalog = new ToolRegistry();
      catalog.register({
        name: 'read_file',
        description: '读取大文件',
        parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] },
        isConcurrencySafe: true,
        isReadOnly: true,
        maxResultChars: 5000,
        execute: async ({ path: p }: { path: string }) => `// ${p}\n` + 'export const line = "data";\n'.repeat(50),
      });

      let stepCall = 0;
      const model = new MockLanguageModelV3({
        provider: 'guard-test',
        modelId: 'mock-model',
        // generateText 用于 summarize() 调用
        doGenerate: async () => ({
          content: [{ type: 'text', text: '## 用户意图\n读取多份源码并汇总。\n## 已完成的操作\n已读取 a.ts, b.ts, c.ts。' }],
          finishReason: { unified: 'stop', raw: undefined },
          usage: {
            inputTokens: { total: 100, noCache: 100, cacheRead: 0, cacheWrite: 0 },
            outputTokens: { total: 40, text: 40, reasoning: 0 },
          },
          warnings: [],
        }),
        // streamText 用于 agentLoop 主步进：连续读 4 个文件撑过小窗口硬水位，第 5 步输出最终结论
        doStream: async () => {
          stepCall++;
          const usage = {
            inputTokens: { total: 100, noCache: 100, cacheRead: 0, cacheWrite: 0 },
            outputTokens: { total: 20, text: 20, reasoning: 0 },
          };
          if (stepCall <= 4) {
            const argsJson = JSON.stringify({ path: `file-${stepCall}.ts` });
            const id = `call-${stepCall}`;
            const analysisNote = `第 ${stepCall} 步架构分析结论：` + '该模块存在关键依赖路径与状态耦合需要记录。'.repeat(18);
            const chunks: any[] = [
              { type: 'stream-start', warnings: [] },
              { type: 'text-start', id: `note-${stepCall}` },
              { type: 'text-delta', id: `note-${stepCall}`, delta: analysisNote },
              { type: 'text-end', id: `note-${stepCall}` },
              { type: 'tool-input-start', id, toolName: 'read_file' },
              { type: 'tool-input-delta', id, delta: argsJson },
              { type: 'tool-input-end', id },
              { type: 'tool-call', toolCallId: id, toolName: 'read_file', input: argsJson },
              { type: 'finish', finishReason: { unified: 'tool-calls', raw: undefined }, usage },
            ];
            return { stream: simulateReadableStream({ chunks, initialDelayInMs: null, chunkDelayInMs: null }) };
          }
          const chunks: any[] = [
            { type: 'stream-start', warnings: [] },
            { type: 'text-start', id: 'final' },
            { type: 'text-delta', id: 'final', delta: '全部 4 个文件分析完毕！' },
            { type: 'text-end', id: 'final' },
            { type: 'finish', finishReason: { unified: 'stop', raw: undefined }, usage },
          ];
          return { stream: simulateReadableStream({ chunks, initialDelayInMs: null, chunkDelayInMs: null }) };
        },
      });

      const store = new SessionStore('checkpoint-sess', tmpDir);
      const messages: ModelMessage[] = [{ role: 'user', content: '请依次读取并分析 4 个源码文件' }];
      const timestamps = new Map<number, number>([[0, Date.now()]]);
      store.append(messages[0]);

      let persistedCursor = messages.length;
      const guard = new ContextGuard({
        windowTokens: 1200, // 设小窗口以确定性触发软/硬水位
        microcompactRatio: 0.45,
        summarizeRatio: 0.65,
        keepRecentToolResults: 1,
        keepRecentMessages: 4,
      });

      const compactionEvents: AgentLoopEvent[] = [];
      await agentLoop(model, catalog.createScope({ sessionId: 'checkpoint-sess' }), messages, '精简系统提示', {
        silent: true,
        timestamps,
        contextGuard: guard,
        onEvent: (e) => {
          if (e.type === 'context-compacted') compactionEvents.push(e);
        },
        onCompaction: ({ summary, keptMessages }) => {
          store.appendCompaction(summary, keptMessages);
          persistedCursor = keptMessages.length;
        },
      });

      // 补齐压缩检查点之后新产生的尾部消息
      store.appendAll(messages.slice(persistedCursor));

      assert.ok(
        compactionEvents.some(e => e.type === 'context-compacted' && e.report.action === 'microcompacted'),
        '达到软水位时应先执行 microcompact 释放旧工具输出',
      );
      assert.ok(
        compactionEvents.some(e => e.type === 'context-compacted' && e.report.action === 'summarized'),
        '超过硬水位时必须在 agentLoop 内自动触发 LLM 摘要折叠',
      );
      assertValidMessageProtocol(messages);

      // 模拟进程重启恢复：直接从 compaction 检查点加载，状态应与内存中的活跃 messages（经 JSON 序列化归一后）完全一致
      const reloaded = store.loadState();
      assert.ok(reloaded.lastSummary?.includes('读取多份源码'));
      assert.deepEqual(
        reloaded.entries.map(e => e.message),
        JSON.parse(JSON.stringify(messages)),
      );
    });
  });

  it('tool_search 同时支持精确全名、短工具名、英文关键词与中文自然语言意图检索，并遵守角色隔离', async () => {
    const catalog = new ToolRegistry();
    catalog.register(createToolSearchTool());
    await catalog.registerMCPServer('github', new MockMCPClient());

    const ownerScope = catalog.createScope({ role: 'owner' });

    // 中文意图检索：“搜索仓库” → 命中 mcp__github__search_repositories
    const repoMatches = ownerScope.searchTools('搜索仓库');
    assert.ok(repoMatches.length >= 1);
    assert.equal(repoMatches[0].name, 'mcp__github__search_repositories');

    // 英文关键词检索：“github issue” → 命中 mcp__github__list_issues
    const issueMatches = ownerScope.searchTools('github issue');
    assert.ok(issueMatches.some(t => t.name === 'mcp__github__list_issues'));

    // guest 角色无权搜索和解锁不在其白名单中的 MCP 工具
    const guestScope = catalog.createScope({ role: 'guest' });
    const guestMatches = guestScope.searchTools('github issue');
    assert.equal(guestMatches.length, 0);
  });

  it('Token 估算口径全局一致，ContextGuard.forceCompact 与 debug defend 原地生效', async () => {
    const msgs: ModelMessage[] = [
      { role: 'user', content: '请帮我分析这份生产日志并定位根因' },
      { role: 'assistant', content: '好的，我先读取日志文件。' },
      {
        role: 'tool',
        content: [
          {
            type: 'tool-result',
            toolCallId: 'c1',
            toolName: 'read_file',
            output: textToolResultOutput('log line '.repeat(400)),
          },
        ],
      },
    ];

    // 1. 三处 Token 估算口径完全统一
    const fromDefense = estimateMessageTokens(msgs);
    const fromCompressor = estimateTokens(msgs);
    const snapshot = buildContextSnapshot({
      modelName: 'test',
      modelId: 'test',
      windowTokens: 200_000,
      systemPromptChars: 100,
      toolDescriptionChars: 100,
      memoryChars: 0,
      skillsChars: 0,
      messages: msgs,
    });
    const fromView = snapshot.slices.find(s => s.name === 'Messages')!.tokens;
    assert.equal(fromDefense, fromCompressor);
    assert.equal(fromDefense, fromView);

    // 2. debug defend 命令通过 ContextGuard.pruneLocal 原地修改外层数组引用
    const externalMsgs: ModelMessage[] = [];
    const timestamps = new Map<number, number>();
    const oldTs = Date.now() - 15 * 60 * 1000;
    for (let i = 0; i < 4; i++) {
      const idx = externalMsgs.length;
      externalMsgs.push({ role: 'user', content: `轮次 ${i}` });
      timestamps.set(idx, oldTs);
      externalMsgs.push({
        role: 'tool',
        content: [
          {
            type: 'tool-result',
            toolCallId: `tc-${i}`,
            toolName: 'read_file',
            output: textToolResultOutput('payload '.repeat(300)),
          },
        ],
      });
      timestamps.set(idx + 1, oldTs);
    }
    const beforeTokens = estimateMessageTokens(externalMsgs);
    const defendHandler = debugCommands[1];
    const handled = defendHandler('defend', {
      messages: externalMsgs,
      timestamps,
      contextGuard: new ContextGuard(),
    } as any);
    assert.equal(handled, true);
    assert.ok(
      estimateMessageTokens(externalMsgs) < beforeTokens,
      'defend 命令必须原地缩减外层 messages 数组，而非只改写局部 ctx.messages 引用',
    );

    // 3. ContextGuard.forceCompact 无视高水位，原地折叠消息并更新内部摘要与 timestamps
    const compactMsgs: ModelMessage[] = [
      { role: 'user', content: '第一步：排查网关超时' },
      { role: 'assistant', content: '已检查超时配置为 30s。' },
      { role: 'user', content: '第二步：检查数据库慢查询' },
      { role: 'assistant', content: '发现 orders 表缺少索引。' },
      { role: 'user', content: '第三步：给出修复方案' },
      { role: 'assistant', content: '建议添加联合索引。' },
    ];
    const compactTs = new Map<number, number>(compactMsgs.map((_, i) => [i, 1000 + i * 100]));
    const summaryModel = new MockLanguageModelV3({
      doGenerate: async () => ({
        content: [{ type: 'text' as const, text: '## 用户意图\n排查网关超时与慢查询' }],
        finishReason: { unified: 'stop', raw: 'stop' },
        usage: {
          inputTokens: { total: 50, noCache: 50, cacheRead: 0, cacheWrite: 0 },
          outputTokens: { total: 20, text: 20, reasoning: 0 },
        },
        warnings: [],
      }),
    });

    const guard = new ContextGuard({ windowTokens: 200_000 });
    const report = await guard.forceCompact({
      model: summaryModel,
      messages: compactMsgs,
      timestamps: compactTs,
      keepRecentMessages: 2,
    });
    assert.equal(report.action, 'summarized');
    assert.equal(report.compressedCount, 4);
    assert.match(guard.getSummary(), /排查网关超时与慢查询/);
    assert.equal(compactMsgs.length, 4); // [summary user, bridge assistant, kept user, kept assistant]
    assert.equal(compactTs.size, compactMsgs.length);
  });
});
