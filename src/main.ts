import dotenv from 'dotenv';
import fs from 'node:fs';
import { type ModelMessage } from 'ai'
import { createOpenAI } from '@ai-sdk/openai';
import { createInterface } from 'node:readline'; // 用于读取用户输入
import { ToolRegistry, type ToolScope } from './tools/registry';
import { allTools } from './tools';
import { agentLoop } from './agent/loop';
import { createMockModel } from './mock-model';
import {
  MockMCPClient,
  RemoteMCPClient,
  StdioMCPClient,
  type IMCPClient,
} from './tools/mcp-client.js';
import { createCliApprovalProvider } from './security/approval.js';
import { classifyBashCommand } from './security/bash-classifier.js';
import { SessionStore } from './session/store';
import { coreRules, deferredTools, PromptBuilder, sessionContext, toolGuide, type PromptContext } from './context/prompt-builder';
import { estimateMessageTokens } from './context/defense';
import { ContextGuard } from './context/guard';
import { UsageTracker } from './usage/tracker';
import { createToolSearchTool } from './tools/tool-search';
import { createDispatcher, type CommandContext } from './commands';
import { MemoryStore } from './memory/store';
import { createMemoryTool } from './tools/memory-tools';
import { debugCommands } from './commands/debug';
import { contextCommands } from './commands/context';
import { memoryCommands } from './commands/memory';
import { createDashScopeEmbedder, createMockEmbedder } from './rag/embedder';
import { SqliteVectorStore } from './rag/sqlite-store.js';
import { createRagTools } from './tools/rag-tools';
import { memoryContext, ragContext } from './context/prompt-pipes';
import { ragCommands } from './commands/rag';
import { dreamCommands } from './commands/dream';
import { SkillLoader } from './skills/loader';
import { createSkillCommands } from './commands/skill';
import { PluginManager } from './plugins/manager';
import { supabasePlugin } from './plugins/supabase-plugin';
import type { PluginDefinition } from './plugins/types';
import { createPluginCommands } from './commands/plugin';
import { ChannelGateway } from './channels/gateway';
import { FeishuChannel } from './channels/feishu';
import { createChannelCommands } from './commands/channel.js';
import { HookPipeline } from './security/hooks';
import { createSecurityCommands } from './commands/security';
import { CronService } from './cron/service';
import { createCronTool } from './tools/cron-tools';
import { createCronCommands } from './commands/cron';
import { SubAgentRegistry } from './agents/registry.js';
import { createSpawnTool } from './tools/spawn-tools.js';
import { createAgentCommands } from './commands/agent.js';
import type { SpawnContext } from './agents/spawn.js';
import { loadConfig } from './config/loader';
import { SuperAgentConfig } from './config/schema';
import { LocalTraceRecorder, pruneOldTraces } from './trace/recorder';
import { createAgentApiServer } from './server/api.js';
import { FinOpsGuard } from './security/guardrails.js';

dotenv.config({ path: ['.env'] });

// ── 加载配置 ────────────────────────────────
const config = loadConfig();

function createModel(cfg: SuperAgentConfig['model'], overrideModelName?: string) {
  const modelName = overrideModelName || cfg.name;
  if (!cfg.apiKey) return createMockModel();
  const provider = createOpenAI({ baseURL: cfg.baseURL, apiKey: cfg.apiKey });
  return provider.chat(modelName);
}
const model = createModel(config.model);
const fallbackModel = config.model.fallbackName
  ? createModel(config.model, config.model.fallbackName)
  : undefined;
const summaryModel = config.model.summaryName
  ? createModel(config.model, config.model.summaryName)
  : undefined;

const finOpsGuard = new FinOpsGuard({
  maxRequestsPerMinute: config.finops.maxRequestsPerMinute,
  dailyUserBudgetUsd: config.finops.dailyUserBudgetUsd,
  dailyGlobalBudgetUsd: config.finops.dailyGlobalBudgetUsd,
  softBudgetRatio: config.finops.softBudgetRatio,
});

function createMCPClientFromConfig(
  serverCfg: SuperAgentConfig['mcpServers'][number],
): IMCPClient {
  if (serverCfg.transport === 'mock') {
    return new MockMCPClient();
  }
  if (serverCfg.transport === 'http') {
    if (!serverCfg.url) {
      throw new Error(`MCP(${serverCfg.name}) transport=http 必须配置 url`);
    }
    return new RemoteMCPClient({
      url: serverCfg.url,
      headers: serverCfg.headers,
      timeoutMs: serverCfg.timeoutMs,
    });
  }
  if (!serverCfg.command) {
    throw new Error(`MCP(${serverCfg.name}) transport=stdio 必须配置 command`);
  }
  return new StdioMCPClient(
    serverCfg.command,
    serverCfg.args,
    serverCfg.env,
    serverCfg.timeoutMs,
  );
}

async function connectMCP() {
  if (config.mcpServers.length === 0) return;

  for (const serverCfg of config.mcpServers) {
    if (!serverCfg.enabled) {
      console.log(`  - MCP:${serverCfg.name} — 已禁用`);
      continue;
    }
    try {
      const client = createMCPClientFromConfig(serverCfg);
      const tools = await registry.registerMCPServer(serverCfg.name, client);
      console.log(`  ✓ MCP:${serverCfg.name} (${serverCfg.transport}) — ${tools.length} 个工具`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error(`  ✗ MCP:${serverCfg.name} 连接失败: ${msg}`);
    }
  }
}

// ── Registry ────────────────────────────────
const registry = new ToolRegistry();
registry.setRole(config.security.defaultRole);
registry.setWorkspaceRoot(config.security.workspaceRoot);
registry.register(...allTools);
registry.register(createToolSearchTool(registry));

// ── RAG ───────────────────────────────
const vectorStore = new SqliteVectorStore('knowledge.db', {
  dimensions: config.rag.embeddingDims,
  batchSize: config.rag.batchSize,
});
const embedFn = process.env.DASHSCOPE_API_KEY
  ? createDashScopeEmbedder(process.env.DASHSCOPE_API_KEY, {
      dimensions: config.rag.embeddingDims,
      batchSize: config.rag.batchSize,
    })
  : createMockEmbedder(config.rag.embeddingDims);
if (config.rag.enabled) {
  registry.register(...createRagTools(vectorStore, embedFn));
}

// ── Memory ────────────────────────────────
const memoryStore = new MemoryStore(config.memory.dataDir);
memoryStore.init();
registry.register(createMemoryTool(memoryStore));

// ── Prompt Builder（静态前缀管道，跨轮次稳定命中 KV Cache） ────────
const builder = new PromptBuilder()
  .pipe('coreRules', coreRules())
  .pipe('toolGuide', toolGuide())
  .pipe('deferredTools', deferredTools())
  .pipe('memoryContext', memoryContext(memoryStore))
  .pipe('ragContext', ragContext(vectorStore))
  .pipe('skillCatalog', () => skillLoader.buildCatalogSection())
  .pipe('sessionContext', sessionContext());

function makePromptCtx(
  scope: ToolScope = registry,
  sessionId = config.session.id,
  sessionMessageCount = 0,
): PromptContext {
  return {
    toolCount: scope.getActiveTools().length,
    deferredToolSummary: scope.getCatalogDeferredSummary(),
    sessionMessageCount,
    sessionId,
  };
}

const tracker = new UsageTracker(config.usage.trackingFile);

// ── Channel Gateway ────────────────────────────────
const gateway = new ChannelGateway({
  model,
  registry,
  tracker,
  defaultRole: config.security.defaultRole,
  enableTrace: true,
  buildSystem: (ctx) =>
    builder.build(
      makePromptCtx(ctx?.scope ?? registry, ctx?.sessionId ?? 'channel', ctx?.messageCount ?? 0),
    ),
});

if (config.channels.feishu.enabled) {
  const feishuChannel = new FeishuChannel({
    appId: config.channels.feishu.appId,
    appSecret: config.channels.feishu.appSecret,
    port: config.channels.feishu.port,
  });
  gateway.register(feishuChannel);
}

// ── Skills ────────────────────────────────
const skillLoader = new SkillLoader('.');
const loadedSkills = skillLoader.load();
const activeSkills = new Set<string>();

// ── Plugins ────────────────────────────────
const pluginManager = new PluginManager(registry);
const availablePlugins = new Map<string, PluginDefinition>([
  ['supabase', supabasePlugin],
]);


// ── Security: Hook Pipeline ────────────────────────────────
const hookPipeline = new HookPipeline();

if (config.security.requireApproval) {
  // HITL 策略 Hook：中危 Shell 命令与敏感配置文件写入需要人工审批
  hookPipeline.registerPre('hitl-policy', (toolName, input) => {
    if (toolName === 'bash' && typeof (input as any)?.command === 'string') {
      const risk = classifyBashCommand((input as any).command);
      if (risk.level === 'moderate') {
        return {
          action: 'ask',
          reason: `中危 Shell 命令 (${risk.reason}): ${(input as any).command}`,
        };
      }
    }
    if (toolName === 'write_file' || toolName === 'edit_file') {
      const target = String((input as any)?.path || '');
      if (/(^|\/)(package\.json|tsconfig\.json|super-agent\.config\.json|Dockerfile|docker-compose\.ya?ml)$/i.test(target)) {
        return {
          action: 'ask',
          reason: `修改关键工程配置文件: ${target}`,
        };
      }
    }
    return { action: 'allow' };
  });
}

if (config.security.auditLog) {
  // 示例 Pre Hook: 写文件前记录日志
  hookPipeline.registerPre('audit-log', (toolName, input) => {
    if (toolName === 'write_file' || toolName === 'edit_file') {
      const path = (input as any)?.path || 'unknown';
      console.log(`  [audit] 文件写入操作: ${toolName} → ${path}`);
    }
    return { action: 'allow' };
  });
}
if (config.security.bashTimestamp) {
  // 示例 Post Hook: 给 bash 输出加时间戳
  hookPipeline.registerPost('bash-timestamp', (toolName, _input, output) => {
    if (toolName === 'bash') {
      const timestamp = new Date().toISOString();
      return {
        action: 'modify',
        modifiedOutput: `[${timestamp}]\n${output}`,
      };
    }
    return { action: 'allow' };
  });
}

registry.setHookPipeline(hookPipeline);

// ── Cron Service ────────────────────────────────
const cronService = new CronService(config.cron.dataDir);
if (config.cron.enabled) {
  registry.register(createCronTool(cronService));
}

// ── Sub-Agent ────────────────────────────────────────
const agentRegistry = new SubAgentRegistry({
  maxSpawnDepth: config.agents.maxSpawnDepth,
  maxConcurrent: config.agents.maxConcurrent,
  defaultTimeout: config.agents.defaultTimeout,
});

function getSpawnCtx(): SpawnContext {
  return {
    model,
    registry,
    agentRegistry,
    tracker,
    buildSystem: (ctx) =>
      builder.build(
        makePromptCtx(ctx?.scope ?? registry, ctx?.sessionId ?? config.session.id, ctx?.messageCount ?? 0),
      ),
    currentDepth: 0,
  };
}

registry.register(createSpawnTool(agentRegistry, getSpawnCtx));

// ── Commands ────────────────────────────────
const dispatch = createDispatcher([
  ...debugCommands,
  ...contextCommands,
  ...memoryCommands,
  ...ragCommands,
  ...dreamCommands,
  ...createSkillCommands(skillLoader, activeSkills),
  ...createPluginCommands(pluginManager, availablePlugins),
  ...createChannelCommands(gateway),
  ...createSecurityCommands(registry, hookPipeline),
  ...createCronCommands(cronService),
  ...createAgentCommands(agentRegistry),
]);

export async function startAgent(options: { headless?: boolean } = {}) {
  const headless = options.headless ?? false;
  await pruneOldTraces('.traces', 14);
  await connectMCP();

  // 按配置文件加载已启用的插件
  console.log('  加载插件...');
  for (const pluginCfg of config.plugins) {
    const def = availablePlugins.get(pluginCfg.name);
    if (!def) {
      console.log(`  ✗ ${pluginCfg.name} — 未知插件`);
      continue;
    }
    if (!pluginCfg.enabled) {
      console.log(`  - ${pluginCfg.name} — 已禁用`);
      continue;
    }
    try {
      const tools = await pluginManager.load(def, pluginCfg.config);
      console.log(`  ✓ ${pluginCfg.name} — ${tools.length} 个工具`);
    } catch {
      console.log(`  ✗ ${pluginCfg.name} — 加载失败`);
    }
  }

  // 启动 Channel
  console.log('  启动 Channel...');
  await gateway.startAll();

  // 启动 Cron
  if (config.cron.enabled) {
    cronService.load();
    cronService.setExecutor({
      runAgentPrompt: async (prompt, timeout) => {
        const cronSessionId = `cron:${Date.now()}`;
        const cronScope = registry.createScope({ sessionId: cronSessionId });
        const cronMessages: ModelMessage[] = [{ role: 'user', content: prompt }];
        const system = builder.build(makePromptCtx(cronScope, cronSessionId, cronMessages.length));
        await agentLoop(model, cronScope, cronMessages, system, {
          tracker,
          tag: '[cron]',
          signal: timeout ? AbortSignal.timeout(timeout) : undefined,
          sessionId: cronSessionId,
        });
        const lastMsg = cronMessages[cronMessages.length - 1];
        if (!lastMsg) return '(无输出)';
        if (typeof lastMsg.content === 'string') return lastMsg.content;
        if (Array.isArray(lastMsg.content)) {
          return lastMsg.content
            .filter((p: any) => p.type === 'text')
            .map((p: any) => p.text)
            .join('') || '(无输出)';
        }
        return String(lastMsg.content);
      },
      notify: (message) => {
        console.log(`\n${message}`);
      },
    });
    cronService.start();
  }

  const rl = createInterface({ input: process.stdin, output: process.stdout });
  const cliScope = registry.createScope({
    sessionId: config.session.id,
    workspaceRoot: config.security.workspaceRoot,
    approvalProvider: createCliApprovalProvider(rl),
    approvalTimeoutMs: config.security.approvalTimeoutMs,
  });
  const store = new SessionStore(config.session.id);
  const shouldContinue = process.argv.includes('--continue') || process.argv.includes('-c');
  let messages: ModelMessage[] = [];
  const timestamps = new Map<number, number>();
  let restoredSummary = '';

  if (shouldContinue && store.exists()) {
    const loaded = store.loadState();
    restoredSummary = loaded.lastSummary ?? '';
    loaded.entries.forEach((entry, idx) => {
      messages.push(entry.message);
      const ts = Date.parse(entry.timestamp);
      timestamps.set(idx, Number.isNaN(ts) ? Date.now() : ts);
    });
    console.log(
      `  [会话] 已恢复会话 "${config.session.id}"（共 ${messages.length} 条活跃消息${restoredSummary ? '，含压缩摘要检查点' : ''}）`,
    );
  }

  const cliGuard = new ContextGuard(undefined, restoredSummary);

  // 启动可选 HTTP/SSE API 网关（headless 容器模式下强制开启）
  let apiServerHandle: ReturnType<ReturnType<typeof createAgentApiServer>['listen']> | undefined;
  let apiRuntime: ReturnType<typeof createAgentApiServer> | undefined;
  if (config.server.enabled || headless) {
    const port = Number(process.env.PORT || config.server.port);
    const host = process.env.HOST || (headless ? '0.0.0.0' : config.server.host);
    apiRuntime = createAgentApiServer({
      model,
      fallbackModel,
      summaryModel,
      registry,
      tracker,
      finOpsGuard,
      maxInputChars: config.finops.maxInputChars,
      redactOutput: config.finops.redactOutput,
      apiKey: process.env.SUPER_AGENT_API_KEY || config.server.apiKey || undefined,
      defaultRole: config.security.defaultRole,
      approvalTimeoutMs: config.security.approvalTimeoutMs,
      buildSystem: (ctx) =>
        builder.build(
          makePromptCtx(ctx?.scope ?? registry, ctx?.sessionId ?? 'http', ctx?.messageCount ?? 0),
        ),
      checkReady: () => ({
        ready: Boolean(model),
        checks: {
          model: { ok: Boolean(model) },
          rag: { ok: true, detail: `${vectorStore.size()} chunks` },
        },
      }),
    });
    apiServerHandle = apiRuntime.listen(port, host);
    console.log(`  ✓ HTTP/SSE API 网关已启动 → http://${host}:${port}`);
  }

  let shuttingDown = false;

  async function shutdown() {
    if (shuttingDown) return;
    shuttingDown = true;
    // 优雅停机序：先标 /readyz=503 并等待在途 Run 排水 → 停入口 → 停调度 → 刷盘 → 关 MCP & SQLite
    if (apiRuntime) {
      const drained = await apiRuntime.drain(config.finops.drainTimeoutMs);
      if (!drained.drainedCleanly) {
        console.log(`  [shutdown] 排水超时，已强制取消剩余 ${drained.remaining} 个在途任务`);
      }
    }
    apiServerHandle?.close();
    cronService.stop();
    await gateway.stopAll();
    await pluginManager.unloadAll();
    await registry.closeAllMCP();
    await tracker.flush();
    vectorStore.close();
    rl.close();
  }

  process.once('SIGINT', () => {
    console.log('\n收到中断信号，正在清理资源...');
    void shutdown().then(() => process.exit(0));
  });
  process.once('SIGTERM', () => {
    void shutdown().then(() => process.exit(0));
  });

  function ask() {
    rl.question('\nYou: ', async (input) => {
      const trimmed = input.trim();
      if (!trimmed || trimmed === 'exit') {
        console.log('Bye!');
        await shutdown();
        return;
      }

      const ctx: CommandContext = {
        messages, timestamps, registry: cliScope, builder, tracker,
        sessionStore: store, model,
        makePromptCtx: () => makePromptCtx(cliScope, config.session.id, messages.length),
        ask,
        memoryStore, vectorStore,
        contextGuard: cliGuard,
      };
      const handled = dispatch(trimmed, ctx);
      if (handled === 'async') return;
      if (handled) { ask(); return; }

      const userMsg: ModelMessage = { role: 'user', content: trimmed };
      messages.push(userMsg);
      timestamps.set(messages.length - 1, Date.now());
      store.append(userMsg);

      const currentSystem = builder.build(makePromptCtx(cliScope, config.session.id, messages.length));
      // 持久化游标：若本轮中途触发了 compaction 检查点，keptMessages 已随检查点整段写入，
      // 因此需要将游标重置为 keptMessages.length，避免结束时把它们重复 append 到 JSONL 中。
      let persistedCursor = messages.length;
      const trace = await LocalTraceRecorder.start({
        sessionId: config.session.id,
        model: model?.modelId || config.model.name,
      });

      try {
        await agentLoop(
          model,
          cliScope,
          messages,
          currentSystem,
          {
            tracker,
            fallbackModel,
            summaryModel,
            trace,
            sessionId: config.session.id,
            timestamps,
            contextGuard: cliGuard,
            onCompaction: ({ summary, keptMessages }) => {
              store.appendCompaction(summary, keptMessages);
              persistedCursor = keptMessages.length;
            },
          },
        );
        await trace.finish('completed');
        console.log(`  [Trace] ${trace.filePath}`);
      } catch (error) {
        await trace.finish('failed', error);
        console.error(`  [Agent] ${error instanceof Error ? error.message : String(error)}`);
        ask();
        return;
      }

      const newMessages = messages.slice(persistedCursor);
      store.appendAll(newMessages);

      console.log(`  [Token] ~${estimateMessageTokens(messages)} tokens`);
      ask();
    });
  }

  const pluginList = pluginManager.list();
  if (pluginList.length > 0) {
    console.log(`  已加载 ${pluginList.length} 个插件：`);
    for (const p of pluginList) {
      console.log(`    ${p.name} — ${p.tools.join(', ')}`);
    }
    console.log('');
  }

  if (loadedSkills.length > 0) {
    console.log(`  发现 ${loadedSkills.length} 个 skill：`);
    for (const s of loadedSkills) console.log(`    /${s.name} — ${s.description}`);
    console.log('');
  }

  const role = cliScope.getRole();
  const toolCount = cliScope.getActiveTools().length;
  const hooks = hookPipeline.list();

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

  const docsDir = config.rag.docsDir;
  if (config.rag.enabled && fs.existsSync(docsDir)) {
    const summary = await vectorStore.syncDirectory(docsDir, embedFn);
    if (summary.added.length > 0 || summary.updated.length > 0 || summary.removed.length > 0) {
      console.log(
        `  知识库增量同步完成：新增 ${summary.added.length}、更新 ${summary.updated.length}、清理 ${summary.removed.length}、未变 ${summary.unchanged.length}（共 ${summary.totalChunks} 个片段）\n`,
      );
    }
  }

  if (!headless) {
    ask();
  }
}
