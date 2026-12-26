import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ModelMessage } from 'ai';
import { SessionStore } from '../src/session/store.js';
import { ConfigError, loadConfig } from '../src/config/loader.js';
import { SuperAgentConfigSchema } from '../src/config/schema.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { allTools } from '../src/tools/index.js';
import { HookPipeline } from '../src/security/hooks.js';
import { MemoryStore } from '../src/memory/store.js';
import { createMemoryTool } from '../src/tools/memory-tools.js';

function withTempDir<T>(fn: (dir: string) => Promise<T> | T): Promise<T> | T {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'super-agent-cfg-test-'));
  const cleanup = () => fs.rmSync(dir, { recursive: true, force: true });
  try {
    const res = fn(dir);
    if (res instanceof Promise) return res.finally(cleanup);
    cleanup();
    return res;
  } catch (err) {
    cleanup();
    throw err;
  }
}

describe('会话持久化、配置校验与权限 Hook 管线测试', () => {
  it('SessionStore 支持 JSONL 追加写入与恢复加载，并跳过损坏行', () => {
    withTempDir((tmpDir) => {
      const prevCwd = process.cwd();
      process.chdir(tmpDir);
      try {
        const store = new SessionStore('prod-user-1');
        assert.equal(store.exists(), false);

        const msgs: ModelMessage[] = [
          { role: 'user', content: '记住我的部署环境是 Node 22' },
          { role: 'assistant', content: '好的，已记录。' },
        ];
        store.appendAll(msgs);
        assert.equal(store.exists(), true);

        // 追加一行损坏的 JSON 模拟意外断电半行写入，验证恢复的容错性
        fs.appendFileSync(path.join(tmpDir, '.sessions', 'prod-user-1.jsonl'), '{broken-json\n');

        const restored = store.load();
        assert.deepEqual(restored, msgs);
      } finally {
        process.chdir(prevCwd);
      }
    });
  });

  it('loadConfig 支持环境变量替换并将旧版 developer 角色平滑归一为 owner', () => {
    withTempDir((tmpDir) => {
      const cfgPath = path.join(tmpDir, 'test.config.json');
      process.env.TEST_SA_API_KEY = 'sk-unit-test-123';
      try {
        fs.writeFileSync(
          cfgPath,
          JSON.stringify({
            model: { apiKey: '${TEST_SA_API_KEY}' },
            security: { defaultRole: 'developer' },
            session: { id: 'team-alpha' },
          }),
        );

    const cfg = loadConfig(cfgPath);
        assert.equal(cfg.model.apiKey, 'sk-unit-test-123');
        assert.equal(cfg.model.name, 'qwen-plus-latest', 'Zod v4 prefault 应补齐内层默认字段');
        assert.equal(cfg.security.defaultRole, 'owner');
        assert.equal(cfg.session.id, 'team-alpha');

        const emptyDefaults = SuperAgentConfigSchema.parse({});
        assert.equal(emptyDefaults.channels.feishu.port, 3000);
        assert.equal(emptyDefaults.rag.enabled, true);
      } finally {
        delete process.env.TEST_SA_API_KEY;
      }
    });
  });

  it('loadConfig 遇到非法 JSON 或 Schema 校验失败时抛出可捕获的 ConfigError 而非退出进程', () => {
    withTempDir((tmpDir) => {
      // 1. 非法 JSON -> PARSE_ERROR
      const brokenPath = path.join(tmpDir, 'broken.json');
      fs.writeFileSync(brokenPath, '{ invalid json');
      assert.throws(
        () => loadConfig(brokenPath),
        (err: unknown) => {
          assert.ok(err instanceof ConfigError);
          assert.equal(err.code, 'PARSE_ERROR');
          assert.equal(err.configPath, brokenPath);
          return true;
        },
      );

      // 2. Schema 校验失败 -> VALIDATION_ERROR + issues
      const invalidSchemaPath = path.join(tmpDir, 'invalid.json');
      fs.writeFileSync(
        invalidSchemaPath,
        JSON.stringify({
          security: { defaultRole: 'superadmin' },
          finops: { maxInputChars: 10 },
        }),
      );
      assert.throws(
        () => loadConfig(invalidSchemaPath),
        (err: unknown) => {
          assert.ok(err instanceof ConfigError);
          assert.equal(err.code, 'VALIDATION_ERROR');
          assert.ok(err.issues.some(i => i.path === 'security.defaultRole'));
          assert.ok(err.issues.some(i => i.path === 'finops.maxInputChars'));
          return true;
        },
      );
    });
  });

  it('memory 工具的 search 操作能正确解包 SearchHit.entry 返回条目信息', async () => {
    await withTempDir(async (tmpDir) => {
      const memStore = new MemoryStore(tmpDir);
      const memTool = createMemoryTool(memStore);

      await memTool.execute({
        action: 'save',
        name: '部署数据库规范',
        description: '生产环境使用 PostgreSQL 16',
        type: 'project',
        content: '修改列类型前必须做兼容性检查。',
      });

      const searchOutput = String(await memTool.execute({ action: 'search', query: 'PostgreSQL 部署' }));
      assert.match(searchOutput, /\[project\] 部署数据库规范 — 生产环境使用 PostgreSQL 16/);
      assert.doesNotMatch(searchOutput, /undefined/);
    });
  });

  it('ToolRegistry 严格执行角色工具权限过滤、Bash 危险命令拦截与 Pre/Post Hook', async () => {
    const registry = new ToolRegistry();
    registry.register(...allTools);

    // guest 角色不应暴露 bash / write_file / edit_file，且生产工具列表不含演示工具
    const guestScope = registry.createScope({ role: 'guest' });
    const guestToolNames = guestScope.getActiveTools().map((t) => t.name);
    assert.ok(!guestToolNames.includes('bash'));
    assert.ok(!guestToolNames.includes('write_file'));
    assert.ok(!guestToolNames.includes('get_weather'));
    assert.ok(!guestToolNames.includes('start_preview'));
    assert.ok(guestToolNames.includes('calculator'));

    // owner 角色下 bash 危险命令必须被确定性拒绝
    const ownerScope = registry.createScope({ role: 'owner' });
    const hooks = new HookPipeline();
    hooks.registerPre('block-expr', (toolName, input: any) => {
      if (toolName === 'calculator' && input?.expression === '999 + 1') {
        return { action: 'block', reason: '测试策略禁止该表达式' };
      }
      return { action: 'allow' };
    });
    hooks.registerPost('tag-output', (toolName, _input, output) => {
      if (toolName === 'calculator') {
        return { action: 'modify', modifiedOutput: `[已审计] ${output}` };
      }
      return { action: 'allow' };
    });
    registry.setHookPipeline(hooks);

    const sdkTools = ownerScope.toAISDKFormat();
    const bashResult = await sdkTools.bash.execute({ command: 'rm -rf /tmp/something' });
    assert.match(bashResult, /\[拒绝执行\] 检测到危险操作/);

    const blockedCalc = await sdkTools.calculator.execute({ expression: '999 + 1' });
    assert.match(blockedCalc, /\[Hook 拦截\] 测试策略禁止该表达式/);

    const allowedCalc = await sdkTools.calculator.execute({ expression: '2 + 3' });
    assert.match(allowedCalc, /^\[已审计\] 2 \+ 3 = 5$/);
  });
});
