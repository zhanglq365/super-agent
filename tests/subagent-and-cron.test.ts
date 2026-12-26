import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ModelMessage } from 'ai';
import { agentLoop } from '../src/agent/loop.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { mockWeatherTool as weatherTool } from './helpers/mock-tools.js';
import { SubAgentRegistry } from '../src/agents/registry.js';
import { createSpawnTool } from '../src/tools/spawn-tools.js';
import { CronService } from '../src/cron/service.js';
import { createScriptedModel } from './helpers/scripted-model.js';

function withTempDir<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'super-agent-sub-cron-test-'));
  return fn(dir).finally(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });
}

describe('Sub-Agent 派发与 Cron 调度链路测试', () => {
  it('父 Agent 调用排他锁工具 spawn_agent 并行派发子 Agent 时不会死锁，且子 Agent 自动排除 spawn_agent 工具', async () => {
    const registry = new ToolRegistry();
    registry.register(weatherTool);

    const agentRegistry = new SubAgentRegistry({
      maxSpawnDepth: 1,
      maxConcurrent: 2,
      defaultTimeout: 5000,
    });

    // 第 1 步：父 Agent 调用 spawn_agent 并行派发 2 个子任务
    // 第 2、3 步：两个子 Agent 各自调用 get_weather 工具（此时父级 spawn_agent 正持有排他锁！）
    // 第 4、5 步：两个子 Agent 各自汇总返回结果
    // 第 6 步：父 Agent 收到两个子 Agent 汇总后输出最终答复
    const model = createScriptedModel([
      {
        type: 'tool-calls',
        calls: [
          {
            toolName: 'spawn_agent',
            args: { tasks: ['查北京天气', '查深圳天气'] },
          },
        ],
      },
      (options) => {
        const toolNames = (options.tools || []).map((t: any) => t.name);
        assert.ok(
          !toolNames.includes('spawn_agent'),
          '子 Agent 工具列表必须排除 spawn_agent 以防无限递归',
        );
        const promptText = JSON.stringify(options.prompt);
        const city = promptText.includes('北京') ? '北京' : '深圳';
        return {
          type: 'tool-calls',
          calls: [{ toolName: 'get_weather', args: { city } }],
        };
      },
      (options) => {
        const promptText = JSON.stringify(options.prompt);
        const city = promptText.includes('北京') ? '北京' : '深圳';
        return {
          type: 'tool-calls',
          calls: [{ toolName: 'get_weather', args: { city } }],
        };
      },
      { type: 'text', text: '子任务汇报：晴天' },
      { type: 'text', text: '子任务汇报：阵雨' },
      { type: 'text', text: '两地天气均已查明。' },
    ]);

    const rootScope = registry.createScope();
    registry.register(
      createSpawnTool(agentRegistry, () => ({
        model,
        registry: rootScope,
        agentRegistry,
        buildSystem: () => '你是主控 Agent',
        currentDepth: 0,
      })),
    );

    const messages: ModelMessage[] = [{ role: 'user', content: '同时派两个子 Agent 查北京和深圳天气' }];
    await agentLoop(model, rootScope, messages, '你是主控 Agent', { maxSteps: 5 });

    const allRuns = agentRegistry.getAllRuns();
    assert.equal(allRuns.length, 2);
    assert.ok(allRuns.every((r) => r.status === 'completed'));
  });

  it('CronService 启动后保持活跃调度，支持触发执行、失败重试自动禁用与干净停止', async () => {
    await withTempDir(async (tmpDir) => {
      const cron = new CronService(tmpDir);
      let executedPrompts: string[] = [];

      cron.setExecutor({
        runAgentPrompt: async (prompt) => {
          executedPrompts.push(prompt);
          if (prompt === 'FAIL_ME') {
            throw new Error('模拟执行异常');
          }
          return `已执行: ${prompt}`;
        },
      });

      cron.add({
        id: 'heartbeat-1',
        name: '快速心跳测试',
        schedule: 'every 1s',
        scheduleType: 'interval',
        enabled: true,
        payload: { type: 'agent', prompt: '检查系统健康' },
        source: 'runtime',
      });

      cron.start();
      try {
        const listAfterStart = cron.list();
        assert.equal(listAfterStart[0].status, 'scheduled', 'start() 后任务状态应为 scheduled 而非被立即 stop');

        // 手动立即触发一次验证执行与日志落盘
        const out = await cron.runNow('heartbeat-1');
        assert.equal(out, '已执行: 检查系统健康');
        assert.equal(executedPrompts.length, 1);
        assert.equal(cron.getRecentLogs('heartbeat-1').length, 1);

        // 验证连续失败达 maxRetries 后自动禁用熔断
        cron.add({
          id: 'flaky-job',
          name: '易错任务',
          schedule: 'every 60s',
          scheduleType: 'interval',
          enabled: true,
          maxRetries: 2,
          payload: { type: 'agent', prompt: 'FAIL_ME' },
          source: 'runtime',
        });

        await cron.runNow('flaky-job');
        await cron.runNow('flaky-job');
        const flakyState = cron.list().find((j) => j.config.id === 'flaky-job');
        assert.equal(flakyState?.config.enabled, false, '连续失败达到 maxRetries 后应自动禁用');
      } finally {
        cron.stop();
      }

      const listAfterStop = cron.list().find((j) => j.config.id === 'heartbeat-1');
      assert.equal(listAfterStop?.status, 'idle', 'stop() 后定时器应被清理');
    });
  });
});
