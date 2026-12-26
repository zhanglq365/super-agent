import fs from 'node:fs';
import { join } from 'node:path';
import { createOpenAI } from '@ai-sdk/openai';
import { ToolRegistry, type ToolScope } from '../tools/registry.js';
import { allTools } from '../tools/index.js';
import { createMockModel } from '../mock-model.js';
import {
  MockMCPClient,
  RemoteMCPClient,
  StdioMCPClient,
  type IMCPClient,
} from '../tools/mcp-client.js';
import { classifyBashCommand } from '../security/bash-classifier.js';
import {
  coreRules,
  deferredTools,
  PromptBuilder,
  sessionContext,
  toolGuide,
  type PromptContext,
} from '../context/prompt-builder.js';
import { UsageTracker } from '../usage/tracker.js';
import { createToolSearchTool } from '../tools/tool-search.js';
import { MemoryStore } from '../memory/store.js';
import { createMemoryTool } from '../tools/memory-tools.js';
import { createDashScopeEmbedder, createMockEmbedder } from '../rag/embedder.js';
import { SqliteVectorStore } from '../rag/sqlite-store.js';
import { createRagTools } from '../tools/rag-tools.js';
import { memoryContext, ragContext } from '../context/prompt-pipes.js';
import { SkillLoader } from '../skills/loader.js';
import { PluginManager } from '../plugins/manager.js';
import { supabasePlugin } from '../plugins/supabase-plugin.js';
import type { PluginDefinition } from '../plugins/types.js';
import { ChannelGateway } from '../channels/gateway.js';
import { FeishuChannel } from '../channels/feishu.js';
import { HookPipeline } from '../security/hooks.js';
import { CronService } from '../cron/service.js';
import { createCronTool } from '../tools/cron-tools.js';
import { SubAgentRegistry } from '../agents/registry.js';
import { createSpawnTool } from '../tools/spawn-tools.js';
import type { SpawnContext, SystemPromptBuildContext } from '../agents/spawn.js';
import { loadConfig } from '../config/loader.js';
import type { SuperAgentConfig } from '../config/schema.js';
import { pruneOldTraces, pruneTempSpillFiles } from '../trace/recorder.js';
import { createAgentApiServer, type AgentApiRuntime } from '../server/api.js';
import { FinOpsGuard } from '../security/guardrails.js';
import { SessionManager } from '../session/manager.js';
import {
  createTurnRunner,
  extractLastAssistantText,
  type RunTurnRequest,
  type TurnResult,
  type TurnRunner,
} from './turn-runner.js';

export {
  createTurnRunner,
  extractLastAssistantText,
  type RunTurnRequest,
  type TurnPreflightResult,
  type TurnResult,
  type TurnRunner,
  type TurnRunnerDeps,
} from './turn-runner.js';

function createModelFromConfig(
  cfg: SuperAgentConfig['model'],
  overrideModelName?: string,
  requireRealModel = false,
) {
  const modelName = overrideModelName || cfg.name;
  if (!cfg.apiKey) {
    if (requireRealModel) {
      throw new Error(
        'Refusing to start in production mode without a configured model API key (set DASHSCOPE_API_KEY / OPENAI_API_KEY or model.apiKey)',
      );
    }
    return createMockModel();
  }
  const provider = createOpenAI({ baseURL: cfg.baseURL, apiKey: cfg.apiKey });
  return provider.chat(modelName);
}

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

export interface CreateAgentRuntimeOptions {
  config?: SuperAgentConfig;
  configPath?: string;
  model?: any;
  fallbackModel?: any;
  summaryModel?: any;
  baseDir?: string;
  dbPath?: string;
  traceDir?: string;
  skillsDir?: string;
  persistSessions?: boolean;
  enableTrace?: boolean;
  silent?: boolean;
}

export interface StartRuntimeOptions {
  headless?: boolean;
  pruneTraces?: boolean;
  connectMcp?: boolean;
  loadPlugins?: boolean;
  startChannels?: boolean;
  startCron?: boolean;
  startServer?: boolean;
  syncDocs?: boolean;
}

export interface AgentRuntime {
  readonly config: SuperAgentConfig;
  readonly model: any;
  readonly fallbackModel?: any;
  readonly summaryModel?: any;
  readonly registry: ToolRegistry;
  readonly sessionManager: SessionManager;
  readonly turnRunner: TurnRunner;
  readonly vectorStore: SqliteVectorStore;
  readonly memoryStore: MemoryStore;
  readonly builder: PromptBuilder;
  readonly tracker: UsageTracker;
  readonly finOpsGuard: FinOpsGuard;
  readonly skillLoader: SkillLoader;
  readonly activeSkills: Set<string>;
  readonly pluginManager: PluginManager;
  readonly availablePlugins: Map<string, PluginDefinition>;
  readonly gateway: ChannelGateway;
  readonly hookPipeline: HookPipeline;
  readonly cronService: CronService;
  readonly agentRegistry: SubAgentRegistry;
  readonly loadedSkillsCount: number;
  getApiRuntime(): AgentApiRuntime | undefined;
  makePromptCtx(scope?: ToolScope, sessionId?: string, sessionMessageCount?: number): PromptContext;
  runTurn(req: RunTurnRequest): Promise<TurnResult>;
  start(options?: StartRuntimeOptions): Promise<void>;
  shutdown(): Promise<void>;
}

/**
 * 应用级深模块工厂（替代 main.ts 顶层全局单例装配）：
 * 零顶层副作用，可直接在进程内多次实例化用于生产启动或集成测试。
 */
export function createAgentRuntime(options: CreateAgentRuntimeOptions = {}): AgentRuntime {
  const config = options.config ?? loadConfig(options.configPath);
  const baseDir = options.baseDir ?? '.';
  const dbPath = options.dbPath ?? config.rag.dbPath;
  const traceDir = options.traceDir ?? '.traces';
  const skillsDir = options.skillsDir ?? '.';
  const persistSessions = options.persistSessions ?? true;
  const enableTrace = options.enableTrace ?? true;
  const isProduction = process.env.NODE_ENV === 'production';

  const model = options.model ?? createModelFromConfig(config.model, undefined, isProduction);
  const fallbackModel =
    options.fallbackModel ??
    (config.model.fallbackName
      ? createModelFromConfig(config.model, config.model.fallbackName, isProduction)
      : undefined);
  const summaryModel =
    options.summaryModel ??
    (config.model.summaryName
      ? createModelFromConfig(config.model, config.model.summaryName, isProduction)
      : undefined);

  const finOpsGuard = new FinOpsGuard({
    maxRequestsPerMinute: config.finops.maxRequestsPerMinute,
    dailyUserBudgetUsd: config.finops.dailyUserBudgetUsd,
    dailyGlobalBudgetUsd: config.finops.dailyGlobalBudgetUsd,
    softBudgetRatio: config.finops.softBudgetRatio,
  });

  // ── Registry ────────────────────────────────
  const registry = new ToolRegistry();
  registry.setRole(config.security.defaultRole);
  registry.setWorkspaceRoot(config.security.workspaceRoot);
  registry.register(...allTools);
  registry.register(createToolSearchTool(registry));

  // ── RAG ─────────────────────────────────────
  const vectorStore = new SqliteVectorStore(dbPath, {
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

  // ── Memory ──────────────────────────────────
  const memoryStore = new MemoryStore(config.memory.dataDir);
  memoryStore.init();
  registry.register(createMemoryTool(memoryStore));

  // ── Skills ──────────────────────────────────
  const skillLoader = new SkillLoader(skillsDir);
  const loadedSkills = skillLoader.load();
  const activeSkills = new Set<string>();

  // ── Prompt Builder ──────────────────────────
  const builder = new PromptBuilder()
    .pipe('coreRules', coreRules())
    .pipe('toolGuide', toolGuide())
    .pipe('deferredTools', deferredTools())
    .pipe('memoryContext', memoryContext(memoryStore))
    .pipe('ragContext', ragContext(vectorStore))
    .pipe('skillCatalog', () => skillLoader.buildCatalogSection())
    .pipe('sessionContext', sessionContext());

  const makePromptCtx = (
    scope: ToolScope = registry,
    sessionId = config.session.id,
    sessionMessageCount = 0,
  ): PromptContext => ({
    toolCount: scope.getActiveTools().length,
    deferredToolSummary: scope.getCatalogDeferredSummary(),
    sessionMessageCount,
    sessionId,
  });

  const buildSystem = (ctx?: SystemPromptBuildContext) =>
    builder.build(
      makePromptCtx(ctx?.scope ?? registry, ctx?.sessionId ?? config.session.id, ctx?.messageCount ?? 0),
    );

  const tracker = new UsageTracker(config.usage.trackingFile);

  // ── 唯一 SessionManager + TurnRunner ────────
  const sessionManager = new SessionManager({
    registry,
    baseDir,
    defaultRole: config.security.defaultRole,
    persist: persistSessions,
  });

  const turnRunner = createTurnRunner({
    model,
    fallbackModel,
    summaryModel,
    registry,
    sessionManager,
    buildSystem,
    tracker,
    finOpsGuard,
    maxInputChars: config.finops.maxInputChars,
    redactOutput: config.finops.redactOutput,
    traceDir,
    enableTrace,
    defaultApprovalTimeoutMs: config.security.approvalTimeoutMs,
  });

  // ── Channel Gateway（共享唯一 TurnRunner & SessionManager） ──
  const gateway = new ChannelGateway({
    model,
    registry,
    tracker,
    sessionManager,
    turnRunner,
    defaultRole: config.security.defaultRole,
    enableTrace,
    traceDir,
    silent: options.silent,
    buildSystem,
  });

  if (config.channels.feishu.enabled) {
    const feishuChannel = new FeishuChannel({
      appId: config.channels.feishu.appId,
      appSecret: config.channels.feishu.appSecret,
      port: config.channels.feishu.port,
      enableDashboard: config.channels.feishu.enableDashboard,
      webhookToken: config.channels.feishu.webhookToken || undefined,
    });
    gateway.register(feishuChannel);
  }

  // ── Plugins ─────────────────────────────────
  const pluginManager = new PluginManager(registry);
  const availablePlugins = new Map<string, PluginDefinition>([
    ['supabase', supabasePlugin],
  ]);

  // ── Security: Hook Pipeline ─────────────────
  const hookPipeline = new HookPipeline();

  if (config.security.requireApproval) {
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
        if (
          /(^|\/)(package\.json|tsconfig\.json|super-agent\.config\.json|Dockerfile|docker-compose\.ya?ml)$/i.test(
            target,
          )
        ) {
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
    hookPipeline.registerPre('audit-log', (toolName, input) => {
      if (toolName === 'write_file' || toolName === 'edit_file') {
        const path = (input as any)?.path || 'unknown';
        console.log(`  [audit] 文件写入操作: ${toolName} → ${path}`);
      }
      return { action: 'allow' };
    });
  }

  if (config.security.bashTimestamp) {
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

  // ── Cron Service ────────────────────────────
  const cronService = new CronService(config.cron.dataDir);
  if (config.cron.enabled) {
    registry.register(createCronTool(cronService));
  }

  // ── Sub-Agent ───────────────────────────────
  const agentRegistry = new SubAgentRegistry({
    maxSpawnDepth: config.agents.maxSpawnDepth,
    maxConcurrent: config.agents.maxConcurrent,
    defaultTimeout: config.agents.defaultTimeout,
  });

  const getSpawnCtx = (): SpawnContext => ({
    model,
    registry,
    agentRegistry,
    tracker,
    buildSystem,
    currentDepth: 0,
  });

  registry.register(createSpawnTool(agentRegistry, getSpawnCtx));

  // ── 生命周期控制 ────────────────────────────
  let apiRuntime: AgentApiRuntime | undefined;
  let apiServerHandle: ReturnType<AgentApiRuntime['listen']> | undefined;
  let maintenanceTimer: ReturnType<typeof setInterval> | undefined;
  let shuttingDown = false;

  const connectMCP = async () => {
    if (config.mcpServers.length === 0) return;
    for (const serverCfg of config.mcpServers) {
      if (!serverCfg.enabled) {
        if (!options.silent) console.log(`  - MCP:${serverCfg.name} — 已禁用`);
        continue;
      }
      try {
        const client = createMCPClientFromConfig(serverCfg);
        const tools = await registry.registerMCPServer(serverCfg.name, client);
        if (!options.silent) {
          console.log(`  ✓ MCP:${serverCfg.name} (${serverCfg.transport}) — ${tools.length} 个工具`);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.error(`  ✗ MCP:${serverCfg.name} 连接失败: ${msg}`);
      }
    }
  };

  const start = async (startOpts: StartRuntimeOptions = {}) => {
    const headless = startOpts.headless ?? false;

    if (startOpts.pruneTraces ?? true) {
      const tmpDir = join(config.security.workspaceRoot, '.tmp');
      await pruneOldTraces(traceDir, 14);
      await pruneTempSpillFiles(tmpDir, 3);
      // 常驻运行期间每 6 小时定期清理过期 Trace 与 bash 临时落盘，防止磁盘爆满
      if (!maintenanceTimer) {
        maintenanceTimer = setInterval(() => {
          void pruneOldTraces(traceDir, 14);
          void pruneTempSpillFiles(tmpDir, 3);
        }, 6 * 60 * 60 * 1000);
        maintenanceTimer.unref?.();
      }
    }

    if (startOpts.connectMcp ?? true) {
      await connectMCP();
    }

    if (startOpts.loadPlugins ?? true) {
      if (!options.silent) console.log('  加载插件...');
      for (const pluginCfg of config.plugins) {
        const def = availablePlugins.get(pluginCfg.name);
        if (!def) {
          if (!options.silent) console.log(`  ✗ ${pluginCfg.name} — 未知插件`);
          continue;
        }
        if (!pluginCfg.enabled) {
          if (!options.silent) console.log(`  - ${pluginCfg.name} — 已禁用`);
          continue;
        }
        try {
          const tools = await pluginManager.load(def, pluginCfg.config);
          if (!options.silent) console.log(`  ✓ ${pluginCfg.name} — ${tools.length} 个工具`);
        } catch {
          if (!options.silent) console.log(`  ✗ ${pluginCfg.name} — 加载失败`);
        }
      }
    }

    if (startOpts.startChannels ?? true) {
      if (!options.silent) console.log('  启动 Channel...');
      await gateway.startAll();
    }

    if ((startOpts.startCron ?? true) && config.cron.enabled) {
      cronService.load();
      cronService.setExecutor({
        runAgentPrompt: async (prompt, timeout) => {
          const cronSessionId = `cron:${Date.now()}`;
          const result = await turnRunner.runTurn({
            sessionId: cronSessionId,
            input: prompt,
            channel: 'cron',
            tag: '[cron]',
            silent: options.silent,
            signal: timeout ? AbortSignal.timeout(timeout) : undefined,
          });
          if (result.status === 'failed' || result.status === 'rejected' || result.status === 'rate_limited') {
            throw new Error(result.error || `Cron turn ${result.status}`);
          }
          return result.replyText || '(无输出)';
        },
        notify: (message) => {
          console.log(`\n${message}`);
        },
      });
      cronService.start();
    }

    const shouldStartServer = startOpts.startServer ?? (config.server.enabled || headless);
    if (shouldStartServer) {
      const port = Number(process.env.PORT || config.server.port);
      const host = process.env.HOST || (headless ? '0.0.0.0' : config.server.host);
      apiRuntime = createAgentApiServer({
        model,
        fallbackModel,
        summaryModel,
        registry,
        sessionManager,
        turnRunner,
        tracker,
        finOpsGuard,
        maxInputChars: config.finops.maxInputChars,
        redactOutput: config.finops.redactOutput,
        apiKey: process.env.SUPER_AGENT_API_KEY || config.server.apiKey || undefined,
        requireAuth: headless || process.env.NODE_ENV === 'production',
        corsOrigins: config.server.corsOrigins,
        maxBodyBytes: config.server.maxBodyBytes,
        defaultRole: config.security.defaultRole,
        approvalTimeoutMs: config.security.approvalTimeoutMs,
        traceDir,
        buildSystem,
        checkReady: () => ({
          ready: Boolean(model),
          checks: {
            model: { ok: Boolean(model) },
            rag: { ok: true, detail: `${vectorStore.size()} chunks` },
          },
        }),
      });
      apiServerHandle = apiRuntime.listen(port, host);
      if (!options.silent) {
        console.log(`  ✓ HTTP/SSE API 网关已启动 → http://${host}:${port}`);
      }
    }

    if (startOpts.syncDocs ?? true) {
      const docsDir = config.rag.docsDir;
      if (config.rag.enabled && fs.existsSync(docsDir)) {
        const summary = await vectorStore.syncDirectory(docsDir, embedFn);
        if (
          !options.silent &&
          (summary.added.length > 0 || summary.updated.length > 0 || summary.removed.length > 0)
        ) {
          console.log(
            `  知识库增量同步完成：新增 ${summary.added.length}、更新 ${summary.updated.length}、清理 ${summary.removed.length}、未变 ${summary.unchanged.length}（共 ${summary.totalChunks} 个片段）\n`,
          );
        }
      }
    }
  };

  const shutdown = async () => {
    if (shuttingDown) return;
    shuttingDown = true;
    if (maintenanceTimer) {
      clearInterval(maintenanceTimer);
      maintenanceTimer = undefined;
    }
    // 优雅停机序：先标 /readyz=503 并等待在途 Run 排水 → 停入口 → 停调度 → 刷盘 → 关 MCP & SQLite
    if (apiRuntime) {
      const drained = await apiRuntime.drain(config.finops.drainTimeoutMs);
      if (!drained.drainedCleanly && !options.silent) {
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
  };

  return {
    config,
    model,
    fallbackModel,
    summaryModel,
    registry,
    sessionManager,
    turnRunner,
    vectorStore,
    memoryStore,
    builder,
    tracker,
    finOpsGuard,
    skillLoader,
    activeSkills,
    pluginManager,
    availablePlugins,
    gateway,
    hookPipeline,
    cronService,
    agentRegistry,
    loadedSkillsCount: loadedSkills.length,
    getApiRuntime: () => apiRuntime,
    makePromptCtx,
    runTurn: (req) => turnRunner.runTurn(req),
    start,
    shutdown,
  };
}
