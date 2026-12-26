import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { ModelMessage } from 'ai';
import { MockLanguageModelV3 } from 'ai/test';
import { createDispatcher, type CommandContext } from '../src/commands/index.js';
import { createSecurityCommands } from '../src/commands/security.js';
import { contextCommands } from '../src/commands/context.js';
import { debugCommands } from '../src/commands/debug.js';
import { ragCommands } from '../src/commands/rag.js';
import { createSkillCommands } from '../src/commands/skill.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { allTools } from '../src/tools/index.js';
import { HookPipeline } from '../src/security/hooks.js';
import { PromptBuilder, coreRules } from '../src/context/prompt-builder.js';
import { ContextGuard } from '../src/context/guard.js';
import { UsageTracker } from '../src/usage/tracker.js';
import { SessionStore } from '../src/session/store.js';
import { SkillLoader } from '../src/skills/loader.js';
import { KnowledgeBase } from '../src/rag/knowledge-base.js';

function withTempDir<T>(fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'super-agent-cmd-test-'));
  return fn(dir).finally(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });
}

describe('CLI 斜杠命令集成测试', () => {
  it('createDispatcher 正确路由 security / debug / rag / skill / context 命令并持久化副作用', async () => {
    await withTempDir(async (tmpDir) => {
      // 准备本地 Skill
      const skillDir = path.join(tmpDir, '.skills', 'release-check');
      fs.mkdirSync(skillDir, { recursive: true });
      fs.writeFileSync(
        path.join(skillDir, 'SKILL.md'),
        '---\nname: release-check\ndescription: 发布前检查清单\n---\n请逐项核对测试、版本与回滚预案。\n',
      );
      const skillLoader = new SkillLoader(tmpDir);
      skillLoader.load();
      const activeSkills = new Set<string>();

      const registry = new ToolRegistry();
      registry.register(...allTools);
      const scope = registry.createScope({ sessionId: 'cmd-sess', role: 'owner' });

      const hookPipeline = new HookPipeline();
      hookPipeline.registerPre('test-pre', () => ({ action: 'allow' }));

      const kb = KnowledgeBase.create({ dbPath: path.join(tmpDir, 'kb.db'), dimensions: 128 });
      const sessionStore = new SessionStore('cmd-sess', tmpDir);
      const contextGuard = new ContextGuard();
      const builder = new PromptBuilder().pipe('core', coreRules());
      const tracker = new UsageTracker();
      const messages: ModelMessage[] = [];
      const timestamps = new Map<number, number>();

      let askCount = 0;
      let askResolve: (() => void) | undefined;
      const waitForAsk = () =>
        new Promise<void>((resolve) => {
          askResolve = resolve;
        });

      const summaryModel = new MockLanguageModelV3({
        doGenerate: async () => ({
          content: [{ type: 'text' as const, text: '## 用户意图\n命令行集成测试摘要' }],
          finishReason: { unified: 'stop', raw: 'stop' },
          usage: {
            inputTokens: { total: 40, noCache: 40, cacheRead: 0, cacheWrite: 0 },
            outputTokens: { total: 15, text: 15, reasoning: 0 },
          },
          warnings: [],
        }),
      });

      const ctx: CommandContext = {
        messages,
        timestamps,
        registry: scope,
        builder,
        tracker,
        sessionStore,
        model: summaryModel,
        contextGuard,
        vectorStore: kb.store,
        makePromptCtx: () => ({
          toolCount: scope.getActiveTools().length,
          deferredToolSummary: '',
          sessionMessageCount: messages.length,
          sessionId: 'cmd-sess',
        }),
        ask: () => {
          askCount++;
          askResolve?.();
        },
      };

      const dispatch = createDispatcher([
        ...createSecurityCommands(scope, hookPipeline),
        ...debugCommands,
        ...ragCommands,
        ...createSkillCommands(skillLoader, activeSkills),
        ...contextCommands,
      ]);

      try {
        // 1. 未匹配普通输入返回 false
        assert.equal(dispatch('hello world', ctx), false);

        // 2. /role 切换角色生效
        assert.equal(dispatch('/role guest', ctx), true);
        assert.equal(scope.getRole(), 'guest');
        assert.equal(dispatch('/role owner', ctx), true);
        assert.equal(scope.getRole(), 'owner');
        assert.equal(dispatch('/hooks', ctx), true);

        // 3. /skill load 将 <system-reminder> 注入消息流并持久化，/skill unload 正常卸载
        assert.equal(dispatch('/skill list', ctx), true);
        assert.equal(dispatch('/skill load release-check', ctx), true);
        assert.equal(activeSkills.has('release-check'), true);
        assert.equal(messages.length, 1);
        assert.match(String(messages[0].content), /<system-reminder>/);
        assert.equal(dispatch('/skill unload release-check', ctx), true);
        assert.equal(activeSkills.has('release-check'), false);

        // 4. sim + status + defend + /rag + /context + /usage
        assert.equal(dispatch('sim', ctx), true);
        assert.equal(messages.length, 21);
        assert.equal(dispatch('status', ctx), true);
        assert.equal(dispatch('defend', ctx), true);
        assert.equal(dispatch('/rag', ctx), true);
        assert.equal(dispatch('/context', ctx), true);
        assert.equal(dispatch('/usage', ctx), true);

        // 5. /compact 异步触发 ContextGuard.forceCompact 并落盘检查点
        const askDone = waitForAsk();
        assert.equal(dispatch('/compact', ctx), 'async');
        await askDone;
        assert.equal(askCount, 1);
        assert.match(contextGuard.getSummary(), /命令行集成测试摘要/);
        assert.ok(messages.length < 21, '压缩后消息数量应显著减少');

        const loaded = sessionStore.loadState();
        assert.ok(loaded.lastSummary && loaded.lastSummary.includes('命令行集成测试摘要'));
      } finally {
        kb.close();
      }
    });
  });
});
