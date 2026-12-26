import dotenv from 'dotenv';
import { createInterface } from 'node:readline';
import { createCliApprovalProvider } from './security/approval.js';
import { estimateMessageTokens } from './context/defense.js';
import { createDispatcher, type CommandContext } from './commands/index.js';
import { debugCommands } from './commands/debug.js';
import { contextCommands } from './commands/context.js';
import { memoryCommands } from './commands/memory.js';
import { ragCommands } from './commands/rag.js';
import { dreamCommands } from './commands/dream.js';
import { createSkillCommands } from './commands/skill.js';
import { createPluginCommands } from './commands/plugin.js';
import { createChannelCommands } from './commands/channel.js';
import { createSecurityCommands } from './commands/security.js';
import { createCronCommands } from './commands/cron.js';
import { createAgentCommands } from './commands/agent.js';
import { createAgentRuntime, type CreateAgentRuntimeOptions } from './runtime/agent-runtime.js';

export { createAgentRuntime } from './runtime/agent-runtime.js';

export async function startAgent(
  options: { headless?: boolean; runtimeOptions?: CreateAgentRuntimeOptions } = {},
) {
  dotenv.config({ path: ['.env'] });
  const headless = options.headless ?? false;

  const runtime = createAgentRuntime(options.runtimeOptions);
  await runtime.start({ headless });

  const rl = headless
    ? undefined
    : createInterface({ input: process.stdin, output: process.stdout });

  const sessionId = runtime.config.session.id;
  const shouldContinue = process.argv.includes('--continue') || process.argv.includes('-c');
  const cliSession = runtime.sessionManager.getOrCreate(sessionId);

  if (shouldContinue && cliSession.messages.length > 0) {
    console.log(
      `  [会话] 已恢复会话 "${sessionId}"（共 ${cliSession.messages.length} 条活跃消息${cliSession.contextGuard.getSummary() ? '，含压缩摘要检查点' : ''}）`,
    );
  } else if (!shouldContinue) {
    // 非 --continue 启动时从空白对话开始，保持原有 CLI 行为
    cliSession.messages.length = 0;
    cliSession.timestamps.clear();
  }

  if (rl) {
    cliSession.toolScope.setApprovalProvider(
      createCliApprovalProvider(rl),
      runtime.config.security.approvalTimeoutMs,
    );
  }

  const dispatch = createDispatcher([
    ...debugCommands,
    ...contextCommands,
    ...memoryCommands,
    ...ragCommands,
    ...dreamCommands,
    ...createSkillCommands(runtime.skillLoader, runtime.activeSkills),
    ...createPluginCommands(runtime.pluginManager, runtime.availablePlugins),
    ...createChannelCommands(runtime.gateway),
    ...createSecurityCommands(cliSession.toolScope, runtime.hookPipeline),
    ...createCronCommands(runtime.cronService),
    ...createAgentCommands(runtime.agentRegistry),
  ]);

  async function shutdown() {
    await runtime.shutdown();
    rl?.close();
  }

  process.once('SIGINT', () => {
    console.log('\n收到中断信号，正在清理资源...');
    void shutdown().then(() => process.exit(0));
  });
  process.once('SIGTERM', () => {
    void shutdown().then(() => process.exit(0));
  });

  const runCliTurn = async (input: string) => {
    const result = await runtime.runTurn({
      sessionId,
      input,
      channel: 'cli',
      enableTrace: true,
    });
    if (result.status === 'failed' || result.status === 'rejected' || result.status === 'rate_limited') {
      console.error(`  [Agent] ${result.error || result.status}`);
    } else if (result.traceFilePath) {
      console.log(`  [Trace] ${result.traceFilePath}`);
    }
    return result;
  };

  function ask() {
    if (!rl) return;
    rl.question('\nYou: ', async (input) => {
      const trimmed = input.trim();
      if (!trimmed || trimmed === 'exit') {
        console.log('Bye!');
        await shutdown();
        return;
      }

      const ctx: CommandContext = {
        messages: cliSession.messages,
        timestamps: cliSession.timestamps,
        registry: cliSession.toolScope,
        builder: runtime.builder,
        tracker: runtime.tracker,
        sessionStore: cliSession.store!,
        model: runtime.model,
        makePromptCtx: () =>
          runtime.makePromptCtx(cliSession.toolScope, sessionId, cliSession.messages.length),
        ask,
        runTurn: runCliTurn,
        memoryStore: runtime.memoryStore,
        vectorStore: runtime.vectorStore,
        contextGuard: cliSession.contextGuard,
      };
      const handled = dispatch(trimmed, ctx);
      if (handled === 'async') return;
      if (handled) {
        ask();
        return;
      }

      const result = await runCliTurn(trimmed);
      if (result.status === 'completed') {
        console.log(`  [Token] ~${estimateMessageTokens(cliSession.messages)} tokens`);
      }
      ask();
    });
  }

  const pluginList = runtime.pluginManager.list();
  if (pluginList.length > 0) {
    console.log(`  已加载 ${pluginList.length} 个插件：`);
    for (const p of pluginList) {
      console.log(`    ${p.name} — ${p.tools.join(', ')}`);
    }
    console.log('');
  }

  const loadedSkills = runtime.skillLoader.list();
  if (loadedSkills.length > 0) {
    console.log(`  发现 ${loadedSkills.length} 个 skill：`);
    for (const s of loadedSkills) console.log(`    /${s.name} — ${s.description}`);
    console.log('');
  }

  const role = cliSession.toolScope.getRole();
  const toolCount = cliSession.toolScope.getActiveTools().length;
  const hooks = runtime.hookPipeline.list();

  console.log('Super Agent v0.17 — Permissions & Hooks (type "exit" to quit)');
  console.log('快捷命令：');
  console.log('  /role [角色]      — 查看/切换角色 (owner|collaborator|guest)');
  console.log('  /hooks            — 查看 Hook 管线');
  console.log('  /channel          — 查看通道');
  console.log('  /plugin           — 查看插件');
  console.log('  /skill            — 查看 skills');
  console.log('  /memory           — 查看记忆');
  console.log('');
  console.log(`  当前角色: ${role}，可用工具: ${toolCount} 个`);
  console.log(`  Hook: ${hooks.pre.length} 个 pre + ${hooks.post.length} 个 post`);
  console.log('');
  console.log('  试试：');
  console.log('    /role guest        — 切换到 guest，bash 等工具被禁用');
  console.log('    测试bash           — 执行 echo，会触发 post hook 加时间戳');
  console.log('    测试危险命令        — 模型尝试 rm -rf，会被 bash classifier 拦截');
  console.log('');

  if (!headless) {
    ask();
  }
}
