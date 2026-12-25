import { jsonSchema } from 'ai';
import type { IMCPClient } from './mcp-client.js';
import type { HookPipeline } from '../security/hooks.js';
import type { Role } from '../security/roles.js';
import { canUseTool } from '../security/roles.js';
import { classifyBashCommand } from '../security/bash-classifier.js';

export interface ToolExecutionContext {
  sessionId?: string;
  role: Role;
  depth: number;
  signal?: AbortSignal;
  scope: ToolScope;
}

export interface ToolDefinition {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
  isConcurrencySafe?: boolean;
  isReadOnly?: boolean;
  maxResultChars?: number;
  execute: (input: any, context?: ToolExecutionContext) => Promise<unknown>;
  profile?: string[];
  shouldDefer?: boolean;
  searchHint?: string;
}

export interface ToolFormatOptions {
  exclude?: Set<string>;
  skipLock?: boolean;
  signal?: AbortSignal;
  sessionId?: string;
}

export interface ChildScopeOptions {
  sessionId?: string;
  role?: Role;
  profile?: string;
  depth?: number;
  excludeTools?: Set<string>;
  allowTools?: Set<string>;
}

/**
 * 会话/运行级工具视图接口：
 * 承载单个会话或子 Agent 的角色权限、已解锁延迟工具与独立读写并发锁，
 * 底层共享同一个无状态的 ToolRegistry 工具目录。
 */
export interface ToolScope {
  getSessionId(): string | undefined;
  getDepth(): number;
  setProfile(profile: string): void;
  getProfile(): string;
  setRole(role: Role): void;
  getRole(): Role;
  markDiscovered(name: string): void;
  get(name: string): ToolDefinition | undefined;
  getAll(): ToolDefinition[];
  getActiveTools(): ToolDefinition[];
  getDeferredToolSummary(): string;
  searchTools(query: string): ToolDefinition[];
  countTokenEstimate(): { active: number; deferred: number; total: number };
  createChildScope(options?: ChildScopeOptions): SessionToolScope;
  toAISDKFormat(options?: Set<string> | ToolFormatOptions): Record<string, any>;
  toAISDKFormatUnlocked(exclude?: Set<string>): Record<string, any>;
}

const DEFAULT_MAX_RESULT_CHARS = 3000;

class ReadWriteLock {
  private exclusiveLock = false;
  private concurrentCount = 0;
  private waitQueue: Array<() => void> = [];

  async acquireConcurrent(): Promise<void> {
    while (this.exclusiveLock) {
      await new Promise<void>(r => this.waitQueue.push(r));
    }
    this.concurrentCount++;
  }

  releaseConcurrent(): void {
    this.concurrentCount--;
    if (this.concurrentCount === 0) this.drainQueue();
  }

  async acquireExclusive(): Promise<void> {
    while (this.exclusiveLock || this.concurrentCount > 0) {
      await new Promise<void>(r => this.waitQueue.push(r));
    }
    this.exclusiveLock = true;
  }

  releaseExclusive(): void {
    this.exclusiveLock = false;
    this.drainQueue();
  }

  private drainQueue(): void {
    const waiting = this.waitQueue.splice(0);
    for (const resolve of waiting) resolve();
  }
}

export interface SessionToolScopeInit {
  sessionId?: string;
  role?: Role;
  profile?: string;
  depth?: number;
  discoveredTools?: Iterable<string>;
  excludeTools?: Set<string>;
  allowTools?: Set<string>;
}

export class SessionToolScope implements ToolScope {
  private activeProfile: string;
  private currentRole: Role;
  private discoveredTools: Set<string>;
  private readonly sessionId?: string;
  private readonly depth: number;
  private readonly excludeTools?: Set<string>;
  private readonly allowTools?: Set<string>;
  private readonly lock = new ReadWriteLock();

  constructor(
    private readonly catalog: ToolRegistry,
    init: SessionToolScopeInit = {},
  ) {
    this.sessionId = init.sessionId;
    this.currentRole = init.role ?? 'owner';
    this.activeProfile = init.profile ?? 'full';
    this.depth = init.depth ?? 0;
    this.discoveredTools = new Set(init.discoveredTools ?? []);
    this.excludeTools = init.excludeTools ? new Set(init.excludeTools) : undefined;
    this.allowTools = init.allowTools ? new Set(init.allowTools) : undefined;
  }

  getSessionId(): string | undefined {
    return this.sessionId;
  }

  getDepth(): number {
    return this.depth;
  }

  setProfile(profile: string): void {
    this.activeProfile = profile;
  }

  getProfile(): string {
    return this.activeProfile;
  }

  setRole(role: Role): void {
    this.currentRole = role;
  }

  getRole(): Role {
    return this.currentRole;
  }

  markDiscovered(name: string): void {
    this.discoveredTools.add(name);
  }

  deleteDiscovered(name: string): void {
    this.discoveredTools.delete(name);
  }

  get(name: string): ToolDefinition | undefined {
    if (this.excludeTools?.has(name)) return undefined;
    if (this.allowTools && !this.allowTools.has(name)) return undefined;
    return this.catalog.get(name);
  }

  getAll(): ToolDefinition[] {
    return this.catalog.getAll().filter(tool => {
      if (this.excludeTools?.has(tool.name)) return false;
      if (this.allowTools && !this.allowTools.has(tool.name)) return false;
      return true;
    });
  }

  getActiveTools(): ToolDefinition[] {
    return this.getAll().filter(tool => {
      if (tool.profile && !tool.profile.includes(this.activeProfile)) {
        return false;
      }
      if (tool.shouldDefer && !this.discoveredTools.has(tool.name)) {
        return false;
      }
      if (!canUseTool(this.currentRole, tool.name)) {
        return false;
      }
      return true;
    });
  }

  getDeferredToolSummary(): string {
    const deferred = this.getAll().filter(tool => {
      if (tool.profile && !tool.profile.includes(this.activeProfile)) return false;
      if (!canUseTool(this.currentRole, tool.name)) return false;
      return tool.shouldDefer && !this.discoveredTools.has(tool.name);
    });

    if (deferred.length === 0) return '';

    const lines = deferred.map(t => {
      const hint = t.searchHint ? ` — ${t.searchHint}` : '';
      return `  - ${t.name}${hint}`;
    });

    return `\n以下工具可用，但需要先通过 tool_search 搜索获取完整定义：\n${lines.join('\n')}`;
  }

  searchTools(query: string): ToolDefinition[] {
    const q = query.trim();
    const results: ToolDefinition[] = [];

    const names = q.includes(',')
      ? q.split(',').map(n => n.trim()).filter(Boolean)
      : [q];

    for (const name of names) {
      const tool = this.get(name);
      if (tool && tool.name !== 'tool_search' && canUseTool(this.currentRole, tool.name)) {
        results.push(tool);
        this.discoveredTools.add(tool.name);
      }
    }

    return results;
  }

  countTokenEstimate(): { active: number; deferred: number; total: number } {
    let active = 0;
    let deferred = 0;

    for (const tool of this.getAll()) {
      if (tool.profile && !tool.profile.includes(this.activeProfile)) continue;
      if (!canUseTool(this.currentRole, tool.name)) continue;

      const schemaSize = JSON.stringify({
        name: tool.name,
        description: tool.description,
        parameters: tool.parameters,
      }).length;
      const tokens = Math.ceil(schemaSize / 4);

      if (tool.shouldDefer && !this.discoveredTools.has(tool.name)) {
        deferred += tokens;
      } else {
        active += tokens;
      }
    }

    return { active, deferred, total: active + deferred };
  }

  createChildScope(options: ChildScopeOptions = {}): SessionToolScope {
    const mergedExcludes = new Set<string>(this.excludeTools ?? []);
    if (options.excludeTools) {
      for (const name of options.excludeTools) mergedExcludes.add(name);
    }

    let mergedAllows: Set<string> | undefined;
    if (this.allowTools && options.allowTools) {
      mergedAllows = new Set([...options.allowTools].filter(n => this.allowTools!.has(n)));
    } else if (options.allowTools) {
      mergedAllows = new Set(options.allowTools);
    } else if (this.allowTools) {
      mergedAllows = new Set(this.allowTools);
    }

    return new SessionToolScope(this.catalog, {
      sessionId: options.sessionId ?? this.sessionId,
      role: options.role ?? this.currentRole,
      profile: options.profile ?? this.activeProfile,
      depth: options.depth ?? this.depth + 1,
      discoveredTools: this.discoveredTools,
      excludeTools: mergedExcludes.size > 0 ? mergedExcludes : undefined,
      allowTools: mergedAllows,
    });
  }

  toAISDKFormat(options?: Set<string> | ToolFormatOptions): Record<string, any> {
    if (options instanceof Set) {
      return this.buildAISDKTools({ exclude: options, skipLock: false });
    }
    return this.buildAISDKTools(options ?? {});
  }

  toAISDKFormatUnlocked(exclude?: Set<string>): Record<string, any> {
    return this.buildAISDKTools({ exclude, skipLock: true });
  }

  private buildAISDKTools(options: ToolFormatOptions): Record<string, any> {
    const result: Record<string, any> = {};
    const activeTools = this.getActiveTools().filter(
      tool => !options.exclude?.has(tool.name),
    );
    const hookPipeline = this.catalog.getHookPipeline();

    for (const tool of activeTools) {
      const maxChars = tool.maxResultChars;
      const executeFn = tool.execute;
      const isSafe = tool.isConcurrencySafe === true;
      const toolName = tool.name;
      const scope = this;

      result[tool.name] = {
        description: tool.description,
        inputSchema: jsonSchema(tool.parameters as any),
        execute: async (input: any) => {
          // Bash 风险检测
          if (toolName === 'bash' && input?.command) {
            const risk = classifyBashCommand(input.command);
            if (risk.level === 'dangerous') {
              return `[拒绝执行] 检测到危险操作: ${risk.reason}\n命令: ${input.command}`;
            }
            if (risk.level === 'moderate') {
              console.log(`  [安全] ⚠ ${risk.reason}: ${input.command}`);
            }
          }

          // Pre Hook
          if (hookPipeline) {
            const preResult = await hookPipeline.runPre(toolName, input);
            if (preResult.action === 'block') {
              return `[Hook 拦截] ${preResult.reason || '操作被阻止'}`;
            }
            if (preResult.action === 'modify' && preResult.modifiedInput !== undefined) {
              input = preResult.modifiedInput;
            }
          }

          if (!options.skipLock) {
            if (isSafe) {
              await scope.lock.acquireConcurrent();
            } else {
              await scope.lock.acquireExclusive();
            }
          }
          try {
            const execCtx: ToolExecutionContext = {
              sessionId: options.sessionId ?? scope.sessionId,
              role: scope.currentRole,
              depth: scope.depth,
              signal: options.signal,
              scope,
            };
            const raw = await executeFn(input, execCtx);
            const text = typeof raw === 'string' ? raw : JSON.stringify(raw, null, 2);
            let output = truncateResult(text, maxChars);

            // Post Hook
            if (hookPipeline) {
              const postResult = await hookPipeline.runPost(toolName, input, output);
              if (postResult.modifiedOutput !== undefined) {
                output = String(postResult.modifiedOutput);
              }
            }

            return output;
          } finally {
            if (!options.skipLock) {
              if (isSafe) {
                scope.lock.releaseConcurrent();
              } else {
                scope.lock.releaseExclusive();
              }
            }
          }
        },
      };
    }
    return result;
  }
}

/**
 * 进程级工具目录（Catalog）：
 * 存储无状态的工具定义、MCP 连接池与 Hook 管线；
 * 多会话并发时通过 `createScope()` 派生彼此隔离的 `SessionToolScope`，
 * 同时保留默认 scope 委托以兼容单会话 CLI 与简单测试。
 */
export class ToolRegistry implements ToolScope {
  private tools = new Map<string, ToolDefinition>();
  private mcpClients: Array<IMCPClient> = [];
  private hookPipeline?: HookPipeline;
  private readonly defaultScope: SessionToolScope;

  constructor() {
    this.defaultScope = new SessionToolScope(this, { sessionId: 'default' });
  }

  createScope(init: SessionToolScopeInit = {}): SessionToolScope {
    return new SessionToolScope(this, {
      role: init.role ?? this.defaultScope.getRole(),
      profile: init.profile ?? this.defaultScope.getProfile(),
      ...init,
    });
  }

  register(...tools: ToolDefinition[]): void {
    for (const tool of tools) {
      this.tools.set(tool.name, tool);
    }
  }

  unregister(name: string): boolean {
    this.defaultScope.deleteDiscovered(name);
    return this.tools.delete(name);
  }

  async registerMCPServer(
    serverName: string,
    client: IMCPClient,
  ): Promise<string[]> {
    await client.connect();
    this.mcpClients.push(client);

    const tools = await client.listTools();
    const registered: string[] = [];

    for (const tool of tools) {
      const prefixedName = `mcp__${serverName}__${tool.name}`;
      if (this.tools.has(prefixedName)) continue;

      const toolClient = client;
      const originalName = tool.name;

      this.register({
        name: prefixedName,
        description: `[MCP:${serverName}] ${tool.description}`,
        parameters: tool.inputSchema as Record<string, unknown>,
        isConcurrencySafe: true,
        isReadOnly: true,
        maxResultChars: 3000,
        profile: ['full'],
        shouldDefer: true,
        searchHint: `${serverName} ${tool.name} ${tool.description}`,
        execute: async (input: any) => {
          return toolClient.callTool(originalName, input);
        },
      });

      registered.push(prefixedName);
    }

    return registered;
  }

  async closeAllMCP(): Promise<void> {
    for (const client of this.mcpClients) {
      await client.close();
    }
    this.mcpClients = [];
  }

  setHookPipeline(pipeline: HookPipeline): void {
    this.hookPipeline = pipeline;
  }

  getHookPipeline(): HookPipeline | undefined {
    return this.hookPipeline;
  }

  get(name: string): ToolDefinition | undefined {
    return this.tools.get(name);
  }

  getAll(): ToolDefinition[] {
    return Array.from(this.tools.values());
  }

  // ── 默认 Scope 委托（兼容单会话与既有调用） ────────────────────────

  getSessionId(): string | undefined {
    return this.defaultScope.getSessionId();
  }

  getDepth(): number {
    return this.defaultScope.getDepth();
  }

  setProfile(profile: string): void {
    this.defaultScope.setProfile(profile);
  }

  getProfile(): string {
    return this.defaultScope.getProfile();
  }

  setRole(role: Role): void {
    this.defaultScope.setRole(role);
  }

  getRole(): Role {
    return this.defaultScope.getRole();
  }

  markDiscovered(name: string): void {
    this.defaultScope.markDiscovered(name);
  }

  getActiveTools(): ToolDefinition[] {
    return this.defaultScope.getActiveTools();
  }

  getDeferredToolSummary(): string {
    return this.defaultScope.getDeferredToolSummary();
  }

  searchTools(query: string): ToolDefinition[] {
    return this.defaultScope.searchTools(query);
  }

  countTokenEstimate(): { active: number; deferred: number; total: number } {
    return this.defaultScope.countTokenEstimate();
  }

  createChildScope(options?: ChildScopeOptions): SessionToolScope {
    return this.defaultScope.createChildScope(options);
  }

  toAISDKFormat(options?: Set<string> | ToolFormatOptions): Record<string, any> {
    return this.defaultScope.toAISDKFormat(options);
  }

  toAISDKFormatUnlocked(exclude?: Set<string>): Record<string, any> {
    return this.defaultScope.toAISDKFormatUnlocked(exclude);
  }
}

export function truncateResult(text: string, maxChars: number = DEFAULT_MAX_RESULT_CHARS): string {
  if (text.length <= maxChars) return text;

  const headSize = Math.floor(maxChars * 0.6);
  const tailSize = maxChars - headSize;
  const head = text.slice(0, headSize);
  const tail = text.slice(-tailSize);
  const dropped = text.length - headSize - tailSize;

  return `${head}\n\n... [省略 ${dropped} 字符] ...\n\n${tail}`;
}
