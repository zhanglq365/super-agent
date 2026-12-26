import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ModelMessage } from 'ai';
import { agentLoop } from '../src/agent/loop.js';
import { createCliLoopRenderer } from '../src/agent/cli-renderer.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { mockWeatherTool as weatherTool } from './helpers/mock-tools.js';
import { UsageTracker, normalizeUsage } from '../src/usage/tracker.js';
import { LocalTraceRecorder, inspectTrace } from '../src/trace/recorder.js';
import { createMockModel, setCacheEnabled } from '../src/mock-model.js';
import { createScriptedModel } from './helpers/scripted-model.js';

function withTempDir<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'super-agent-loop-test-'));
  return fn(dir).finally(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });
}

describe('agentLoop 状态机与轨迹回放测试', () => {
  it('完成多步工具调用闭环并生成可检视的本地 Trace 记录', async () => {
    await withTempDir(async (tmpDir) => {
      const registry = new ToolRegistry();
      registry.register(weatherTool);

      const model = createScriptedModel([
        {
          type: 'tool-calls',
          calls: [{ toolName: 'get_weather', args: { city: '北京' } }],
          usage: { noCacheInputTokens: 100, cacheWriteTokens: 500, outputTokens: 30 },
        },
        {
          type: 'text',
          text: '北京今天是晴天，15-25°C。',
          usage: { noCacheInputTokens: 60, cacheReadTokens: 500, outputTokens: 25 },
        },
      ]);

      const messages: ModelMessage[] = [{ role: 'user', content: '北京天气怎么样？' }];
      const tracker = new UsageTracker(path.join(tmpDir, 'usage.jsonl'));
      const trace = await LocalTraceRecorder.start({
        directory: path.join(tmpDir, 'traces'),
        sessionId: 'test-session',
        model: 'mock-model',
      });

      await agentLoop(model, registry.createScope(), messages, '你是测试助手', {
        tracker,
        maxSteps: 5,
        trace,
      });
      await trace.finish('completed');

      assert.equal(model.doStreamCalls.length, 2);
      // 消息序列应为: user -> assistant(tool-call) -> tool(tool-result) -> assistant(text)
      assert.equal(messages.length, 4);
      assert.equal(messages[1].role, 'assistant');
      assert.equal(messages[2].role, 'tool');
      assert.equal(messages[3].role, 'assistant');

      const totals = tracker.totals();
      assert.equal(totals.steps, 2);
      assert.equal(totals.inputTokens, 160);
      assert.equal(totals.cacheWriteTokens, 500);
      assert.equal(totals.cacheReadTokens, 500);
      assert.equal(totals.outputTokens, 55);
      assert.ok(totals.savedCost > 0, '命中缓存后应产生正的成本节省');

      const summary = await inspectTrace(trace.filePath);
      assert.match(summary, /Step 1/);
      assert.match(summary, /tools: get_weather/);
      assert.match(summary, /Status: completed/);
    });
  });

  it('遇到 429 限流临时错误时自动按指数退避重试并恢复', async () => {
    const registry = new ToolRegistry();
    const model = createScriptedModel([
      { type: 'error', error: new Error('429 Too Many Requests') },
      { type: 'text', text: '重试后成功响应' },
    ]);

    const messages: ModelMessage[] = [{ role: 'user', content: '你好' }];
    await agentLoop(model, registry.createScope(), messages, '你是测试助手');

    assert.equal(model.doStreamCalls.length, 2);
    assert.equal(messages.length, 2);
  });

  it('遇到连续重复工具调用时先注入系统警告，达到严重阈值后强制熔断退出', async () => {
    const registry = new ToolRegistry();
    registry.register(weatherTool);

    // 连续 10 次相同参数的工具调用：第 6 次触发 warning 注入系统提醒，第 9 次触发 critical 熔断
    const repeatedSteps = Array.from({ length: 10 }, () => ({
      type: 'tool-calls' as const,
      calls: [{ toolName: 'get_weather', args: { city: '上海' } }],
    }));
    const model = createScriptedModel(repeatedSteps);

    const messages: ModelMessage[] = [{ role: 'user', content: '一直查上海天气' }];
    await agentLoop(model, registry.createScope(), messages, '你是测试助手', { maxSteps: 15 });

    assert.ok(model.doStreamCalls.length < 10, `应在耗尽剧本前触发熔断，实际调用 ${model.doStreamCalls.length} 次`);
    const hasWarningReminder = messages.some(
      (m) => m.role === 'user' && typeof m.content === 'string' && m.content.includes('[系统提醒]'),
    );
    assert.ok(hasWarningReminder, '熔断前应向对话注入 [系统提醒] 引导模型换思路');
  });

  it('内置 createMockModel 在 AI SDK v7 下能正确跑通流式缓存写入与缓存命中', async () => {
    setCacheEnabled(true);
    const registry = new ToolRegistry();
    registry.register(weatherTool);
    const mockModel = createMockModel();
    const tracker = new UsageTracker();

    // 构造超过 512 tokens (~1800 chars) 的静态 System Prompt 以触发 MockModel 的前缀缓存
    const longStaticSystem = '你是生产级 Super Agent。\n' + '静态行为准则与安全规范条目。'.repeat(150);

    const scope = registry.createScope();
    const turn1: ModelMessage[] = [{ role: 'user', content: '你好' }];
    await agentLoop(mockModel, scope, turn1, longStaticSystem, { tracker });
    assert.ok(tracker.totals().cacheWriteTokens >= 512, '首轮应产生 cacheWriteTokens');
    assert.equal(tracker.totals().cacheReadTokens, 0);

    const turn2: ModelMessage[] = [...turn1, { role: 'user', content: '再聊一句' }];
    await agentLoop(mockModel, scope, turn2, longStaticSystem, { tracker });
    assert.ok(tracker.totals().cacheReadTokens >= 512, '相同静态前缀的第二轮应命中 cacheReadTokens');
  });

  it('normalizeUsage 同时兼容 AI SDK v7 inputTokenDetails 与 v5 旧版平铺字段', () => {
    const v7Normalized = normalizeUsage({
      inputTokens: 1200,
      inputTokenDetails: {
        noCacheTokens: 200,
        cacheReadTokens: 800,
        cacheWriteTokens: 200,
      },
      outputTokens: 150,
    });
    assert.deepEqual(v7Normalized, {
      inputTokens: 200,
      outputTokens: 150,
      cacheReadTokens: 800,
      cacheWriteTokens: 200,
    });

    const v5Normalized = normalizeUsage({
      inputTokens: 1000,
      cachedInputTokens: 750,
      cacheCreationInputTokens: 0,
      outputTokens: 80,
    });
    assert.deepEqual(v5Normalized, {
      inputTokens: 250,
      outputTokens: 80,
      cacheReadTokens: 750,
      cacheWriteTokens: 0,
    });
  });

  it('createCliLoopRenderer 适配器将无头事件流渲染为终端日志与流式文本', () => {
    const lines: string[] = [];
    const chunks: string[] = [];
    const renderer = createCliLoopRenderer({
      log: (line) => lines.push(line),
      writeStdout: (text) => chunks.push(text),
    });

    renderer({ type: 'step-start', step: 1, maxSteps: 5, isSummaryStep: false });
    renderer({ type: 'text-delta', text: '你好' });
    renderer({ type: 'text-delta', text: '世界' });
    renderer({
      type: 'step-finish',
      step: 1,
      usage: { inputTokens: 10, outputTokens: 5, cacheReadTokens: 100, cacheWriteTokens: 0 },
      cost: 0.001,
      totalTokens: 115,
      tokenBudget: 200_000,
      hasToolCall: false,
    });
    renderer({ type: 'stopped', reason: 'completed' });

    assert.equal(chunks.join(''), '你好世界');
    assert.ok(lines.some(l => l.includes('--- Step 1 ---')));
    assert.ok(lines.some(l => l.includes('cache hit') && l.includes('read 100')));
  });
});
