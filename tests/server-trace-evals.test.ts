import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import { join } from 'node:path';
import type { ModelMessage } from 'ai';
import { createAgentApiServer } from '../src/server/api.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { mockWeatherTool as weatherTool } from './helpers/mock-tools.js';
import { HookPipeline } from '../src/security/hooks.js';
import { StructuredLogger, runWithLogContext, type LogEntry } from '../src/observability/logger.js';
import { LocalTraceRecorder, inspectTrace } from '../src/trace/recorder.js';
import { SubAgentRegistry } from '../src/agents/registry.js';
import { createSpawnTool } from '../src/tools/spawn-tools.js';
import { agentLoop } from '../src/agent/loop.js';
import { createScriptedModel } from './helpers/scripted-model.js';
import { runEvalSuite } from '../evals/runner.js';

interface ParsedSSE {
  event: string;
  data: any;
}

function parseSSEText(raw: string): ParsedSSE[] {
  const blocks = raw.split(/\n\n+/).filter(b => b.trim().length > 0);
  const events: ParsedSSE[] = [];
  for (const block of blocks) {
    let event = 'message';
    let dataStr = '';
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) dataStr += line.slice(5).trim();
    }
    if (dataStr) {
      events.push({ event, data: JSON.parse(dataStr) });
    }
  }
  return events;
}

async function withTempDir(fn: (dir: string) => Promise<void>) {
  const dir = await fs.mkdtemp(join(os.tmpdir(), 'super-agent-step6-'));
  try {
    await fn(dir);
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
}

test('StructuredLogger：基于 AsyncLocalStorage 自动透传 traceId/sessionId 并脱敏密钥', async () => {
  const captured: LogEntry[] = [];
  const log = new StructuredLogger({
    format: 'json',
    sink: (_line, entry) => captured.push(entry),
  });

  await runWithLogContext({ traceId: 'tr-123', sessionId: 'sess-1', channel: 'http' }, async () => {
    await Promise.resolve();
    log.info('tool.called', { toolName: 'fetch', apiKey: 'sk-super-secret' });
  });

  assert.equal(captured.length, 1);
  assert.equal(captured[0].traceId, 'tr-123');
  assert.equal(captured[0].sessionId, 'sess-1');
  assert.equal(captured[0].channel, 'http');
  assert.equal(captured[0].apiKey, '[REDACTED]');
});

test('HTTP/SSE 服务网关：探针、Bearer 鉴权、SSE 流式事件、HITL /approve 唤醒与 /cancel 取消', async () => {
  await withTempDir(async (dir) => {
    const registry = new ToolRegistry();
    registry.register(weatherTool);
    let deployRan = false;
    registry.register({
      name: 'deploy_release',
      description: '发布版本',
      parameters: { type: 'object', properties: { tag: { type: 'string' } }, required: ['tag'] },
      execute: async ({ tag }: { tag: string }) => {
        deployRan = true;
        return `released:${tag}`;
      },
    });
    registry.register({
      name: 'slow_task',
      description: '模拟长耗时工具',
      parameters: { type: 'object', properties: {} },
      execute: async (_input, ctx) => {
        if (ctx?.signal?.aborted) return 'aborted-in-tool';
        return new Promise<string>((resolve) => {
          const timer = setTimeout(() => resolve('finished'), 5000);
          ctx?.signal?.addEventListener(
            'abort',
            () => {
              clearTimeout(timer);
              resolve('aborted-in-tool');
            },
            { once: true },
          );
        });
      },
    });

    const hooks = new HookPipeline();
    hooks.registerPre('approve-deploy', (toolName) => {
      if (toolName === 'deploy_release') {
        return { action: 'ask', reason: '发布版本需人工确认' };
      }
      return { action: 'allow' };
    });
    registry.setHookPipeline(hooks);

    const model = createScriptedModel([
      // Run 1: 常规流式问答 + 工具调用
      { type: 'tool-calls', calls: [{ toolCallId: 'w1', toolName: 'get_weather', args: { city: '北京' } }] },
      { type: 'text', text: '北京今天晴朗。' },
      // Run 2: HITL 审批挂起 + /approve 唤醒
      { type: 'tool-calls', calls: [{ toolCallId: 'd1', toolName: 'deploy_release', args: { tag: 'v1.2.0' } }] },
      { type: 'text', text: '已发布 v1.2.0。' },
      // Run 3: 长耗时工具 + /cancel 取消
      { type: 'tool-calls', calls: [{ toolCallId: 's1', toolName: 'slow_task', args: {} }] },
      { type: 'text', text: '不应到达' },
    ]);

    let readyFlag = true;
    const runtime = createAgentApiServer({
      model,
      registry,
      apiKey: 'secret-token',
      baseDir: dir,
      traceDir: join(dir, 'traces'),
      buildSystem: () => 'You are an API test agent.',
      checkReady: () => ({ ready: readyFlag, checks: { model: { ok: readyFlag } } }),
    });

    // 1. /healthz & /readyz
    const healthRes = await runtime.app.request('/healthz');
    assert.equal(healthRes.status, 200);
    const healthJson = (await healthRes.json()) as any;
    assert.equal(healthJson.status, 'ok');

    const readyOk = await runtime.app.request('/readyz');
    assert.equal(readyOk.status, 200);
    readyFlag = false;
    const readyFail = await runtime.app.request('/readyz');
    assert.equal(readyFail.status, 503);
    readyFlag = true;

    // 2. Bearer 鉴权拦截
    const unauth = await runtime.app.request('/api/v1/sessions/s1/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: 'hi' }),
    });
    assert.equal(unauth.status, 401);

    // 3. 完整 SSE 流式对话
    const run1Res = await runtime.app.request('/api/v1/sessions/s1/runs', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer secret-token',
      },
      body: JSON.stringify({ input: '查北京天气' }),
    });
    assert.equal(run1Res.status, 200);
    assert.match(run1Res.headers.get('content-type') || '', /text\/event-stream/);
    const run1Events = parseSSEText(await run1Res.text());
    const eventNames = run1Events.map(e => e.event);
    assert.ok(eventNames.includes('run.started'));
    assert.ok(eventNames.includes('tool.called'));
    assert.ok(eventNames.includes('tool.completed'));
    assert.ok(eventNames.includes('text.delta'));
    assert.ok(eventNames.includes('run.completed'));

    // 4. HITL 审批流：SSE 收到 approval.required 后，通过 /approve 放行
    const run2Res = await runtime.app.request('/api/v1/sessions/s2/runs', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer secret-token',
      },
      body: JSON.stringify({ input: '发布 v1.2.0' }),
    });
    const reader2 = run2Res.body!.getReader();
    const decoder = new TextDecoder();
    let buf2 = '';
    let approved = false;

    while (true) {
      const { value, done } = await reader2.read();
      if (done) break;
      buf2 += decoder.decode(value, { stream: true });
      if (!approved && buf2.includes('event: approval.required')) {
        const parsed = parseSSEText(buf2);
        const apprEv = parsed.find(e => e.event === 'approval.required')!;
        const apprRes = await runtime.app.request(`/api/v1/runs/${apprEv.data.runId}/approve`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: 'Bearer secret-token',
          },
          body: JSON.stringify({ decision: 'allow-once' }),
        });
        assert.equal(apprRes.status, 200);
        approved = true;
      }
    }
    assert.equal(approved, true);
    assert.equal(deployRan, true);
    const run2Events = parseSSEText(buf2);
    assert.ok(run2Events.some(e => e.event === 'run.completed'));

    // 5. /cancel 实时取消在途任务
    const run3Res = await runtime.app.request('/api/v1/sessions/s3/runs', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer secret-token',
      },
      body: JSON.stringify({ input: '跑长任务' }),
    });
    const reader3 = run3Res.body!.getReader();
    let buf3 = '';
    let cancelled = false;
    const cancelStart = Date.now();

    while (true) {
      const { value, done } = await reader3.read();
      if (done) break;
      buf3 += decoder.decode(value, { stream: true });
      if (!cancelled && buf3.includes('event: tool.called')) {
        const parsed = parseSSEText(buf3);
        const started = parsed.find(e => e.event === 'run.started')!;
        const cancelRes = await runtime.app.request(`/api/v1/runs/${started.data.runId}/cancel`, {
          method: 'POST',
          headers: { Authorization: 'Bearer secret-token' },
        });
        assert.equal(cancelRes.status, 200);
        cancelled = true;
      }
    }
    assert.equal(cancelled, true);
    assert.ok(Date.now() - cancelStart < 2000, '取消任务应在 2 秒内快速结束');
    const run3Events = parseSSEText(buf3);
    assert.ok(run3Events.some(e => e.event === 'run.cancelled'));
  });
});

test('层级化 Trace Span 树：串联主 Agent → spawn_agent → Sub-Agent → 工具调用并渲染瀑布图', async () => {
  await withTempDir(async (dir) => {
    const registry = new ToolRegistry();
    registry.register(weatherTool);
    const agentRegistry = new SubAgentRegistry({ maxSpawnDepth: 1, maxConcurrent: 2, defaultTimeout: 5000 });

    const model = createScriptedModel([
      // 父 Agent Step 1: 派发子 Agent
      { type: 'tool-calls', calls: [{ toolCallId: 'sp1', toolName: 'spawn_agent', args: { task: '查北京天气' } }] },
      // 子 Agent Step 1: 调 get_weather
      { type: 'tool-calls', calls: [{ toolCallId: 'subw1', toolName: 'get_weather', args: { city: '北京' } }] },
      // 子 Agent Step 2: 返回结论
      { type: 'text', text: '北京晴' },
      // 父 Agent Step 2: 汇总
      { type: 'text', text: '子任务结果：北京晴' },
    ]);

    const rootScope = registry.createScope();
    registry.register(
      createSpawnTool(agentRegistry, () => ({
        model,
        registry: rootScope,
        agentRegistry,
        buildSystem: () => 'test',
        currentDepth: 0,
        silent: true,
      })),
    );

    const trace = await LocalTraceRecorder.start({
      directory: dir,
      sessionId: 'span-tree-test',
      model: 'scripted-model',
    });

    const messages: ModelMessage[] = [{ role: 'user', content: '派子任务查天气' }];
    await agentLoop(model, rootScope, messages, 'test', {
      trace,
      contextGuard: false,
    });
    await trace.finish('completed');

    const report = await inspectTrace(trace.filePath);
    assert.match(report, /Span Tree:/);
    assert.match(report, /\[llm\] step-1/);
    assert.match(report, /\[tool\] spawn_agent/);
    assert.match(report, /\[subagent\] subagent:/);
    assert.match(report, /\[tool\] get_weather/);
  });
});

test('Agent Evals 基准测试套件：全部 10 条离线用例 100% 通过', async () => {
  const report = await runEvalSuite();
  assert.equal(report.total, 10);
  assert.equal(report.failed, 0, `存在失败评测用例: ${JSON.stringify(report.results.filter(r => !r.passed))}`);
  assert.equal(report.passRate, 1);
  assert.ok(report.cacheHitRate > 0);
});

test('P2-2 可观测性：/metrics 鉴权保护、Prometheus 与 JSON 指标输出、/readyz 真实依赖探活', async () => {
  await withTempDir(async (dir) => {
    const registry = new ToolRegistry();
    const model = createScriptedModel([{ type: 'text', text: 'ok' }]);
    let dbHealthy = true;

    const api = createAgentApiServer({
      model,
      registry,
      buildSystem: () => 'test',
      apiKey: 'metrics-secret',
      baseDir: dir,
      traceDir: join(dir, 'traces'),
      persistSessions: false,
      checkReady: () => ({
        ready: dbHealthy,
        checks: {
          model: { ok: true },
          rag: { ok: dbHealthy, detail: dbHealthy ? '0 chunks' : 'database closed' },
        },
      }),
    });

    // 1. /metrics 在配置 apiKey 时强制 Bearer 鉴权
    const unauthMetrics = await api.app.request('/metrics');
    assert.equal(unauthMetrics.status, 401);

    // 2. 跑一次成功请求后校验 Prometheus 指标计数
    const runResp = await api.app.request('/api/v1/sessions/m1/runs', {
      method: 'POST',
      headers: {
        Authorization: 'Bearer metrics-secret',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ input: 'hello' }),
    });
    assert.equal(runResp.status, 200);
    await runResp.text();

    const promResp = await api.app.request('/metrics', {
      headers: { Authorization: 'Bearer metrics-secret' },
    });
    assert.equal(promResp.status, 200);
    assert.match(promResp.headers.get('content-type') || '', /text\/plain/);
    const promText = await promResp.text();
    assert.match(promText, /super_agent_runs_total\{status="completed"\} 1/);
    assert.match(promText, /super_agent_sessions_active 1/);
    assert.match(promText, /super_agent_memory_rss_bytes \d+/);

    // 3. ?format=json 输出结构化指标
    const jsonResp = await api.app.request('/metrics?format=json', {
      headers: { Authorization: 'Bearer metrics-secret' },
    });
    assert.equal(jsonResp.status, 200);
    const jsonBody = (await jsonResp.json()) as any;
    assert.equal(jsonBody.runs.completed, 1);
    assert.equal(jsonBody.activeSessions, 1);

    // 4. 依赖异常时 /readyz 返回 503
    dbHealthy = false;
    const notReadyResp = await api.app.request('/readyz');
    assert.equal(notReadyResp.status, 503);
    const notReadyBody = (await notReadyResp.json()) as any;
    assert.equal(notReadyBody.status, 'not_ready');
    assert.equal(notReadyBody.checks.rag.ok, false);
  });
});
