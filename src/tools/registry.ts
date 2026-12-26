import { jsonSchema } from 'ai';
import type { IMCPClient } from './mcp-client.js';
import type { HookPipeline } from '../security/hooks.js';
import type { Role } from '../security/roles.js';
import { canUseTool } from '../security/roles.js';
import { classifyBashCommand } from '../security/bash-classifier.js';
import {
  DEFAULT_APPROVAL_TIMEOUT_MS,
  requestApprovalWithTimeout,
  type ApprovalProvider,
} from '../security/approval.js';

import type { LocalTraceRecorder } from '../trace/recorder.js';

export interface ToolExecutionContext {
  sessionId?: string;
  role: Role;
  depth: number;
  signal?: AbortSignal;
  workspaceRoot?: string;
  trace?: LocalTraceRecorder;
  parentSpanId?: string;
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
  trace?: LocalTraceRecorder;
  parentSpanId?: string;
}

export interface ChildScopeOptions {
  sessionId?: string;
  role?: Role;
  profile?: string;
  depth?: number;
  workspaceRoot?: string;
  approvalProvider?: ApprovalProvider;
  approvalTimeoutMs?: number;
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
  getCatalogDeferredSummary(): string;
  searchTools(query: string, topK?: number): ToolDefinition[];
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
  workspaceRoot?: string;
  approvalProvider?: ApprovalProvider;
  approvalTimeoutMs?: number;
  discoveredTools?: Iterable<string>;
  excludeTools?: Set<string>;
  allowTools?: Set<string>;
}

export class SessionToolScope implements ToolScope {
  private activeProfile: string;
  private currentRole: Role;
  private discoveredTools: Set<string>;
  private sessionApprovedTools = new Set<string>();
  private workspaceRoot?: string;
  private approvalProvider?: ApprovalProvider;
  private approvalTimeoutMs: number;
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
    this.workspaceRoot = init.workspaceRoot;
    this.approvalProvider = init.approvalProvider;
    this.approvalTimeoutMs = init.approvalTimeoutMs ?? DEFAULT_APPROVAL_TIMEOUT_MS;
    this.discoveredTools = new Set(init.discoveredTools ?? []);
    this.excludeTools = init.excludeTools ? new Set(init.excludeTools) : undefined;
    this.allowTools = init.allowTools ? new Set(init.allowTools) : undefined;
  }

  setWorkspaceRoot(root: string): void {
    this.workspaceRoot = root;
  }

  getWorkspaceRoot(): string | undefined {
    return this.workspaceRoot;
  }

  setApprovalProvider(provider: ApprovalProvider | undefined, timeoutMs?: number): void {
    this.approvalProvider = provider;
    if (timeoutMs !== undefined) this.approvalTimeoutMs = timeoutMs;
  }

  getApprovalProvider(): ApprovalProvider | undefined {
    return this.approvalProvider;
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

    return formatDeferredLines(deferred);
  }

  /**
   * 返回当前角色与 Profile 下所有延迟工具的静态目录（不随 discoveredTools 动态删减，保证 System Prompt 前缀稳定）。
   */
  getCatalogDeferredSummary(): string {
    const deferred = this.getAll().filter(tool => {
      if (tool.profile && !tool.profile.includes(this.activeProfile)) return false;
      if (!canUseTool(this.currentRole, tool.name)) return false;
      return Boolean(tool.shouldDefer);
    });

    return formatDeferredLines(deferred);
  }

  /**
   * 延迟工具检索（支持逗号分隔多查询）：
   * 1. 先尝试精确全名匹配（兼容旧版直接传 toolName）；
   * 2. 再回退到中英文分词加权模糊检索（兼容自然语言意图查询，如“搜索仓库” / “github issue”）。
   * 命中的工具会被加入当前会话的 `discoveredTools`，在下一步正式暴露完整 Schema，
   * 全程受 `profile` 与 `currentRole` 双重过滤，防止越权解锁工具。
   */
  searchTools(query: string, topK = 5): ToolDefinition[] {
    const q = query.trim();
    if (!q) return [];

    const matched = new Map<string, ToolDefinition>();
    const segments = q.includes(',')
      ? q.split(',').map(n => n.trim()).filter(Boolean)
      : [q];

    const candidates = this.getAll().filter(
      tool =>
        tool.name !== 'tool_search' &&
        (!tool.profile || tool.profile.includes(this.activeProfile)) &&
        canUseTool(this.currentRole, tool.name),
    );

    for (const seg of segments) {
      // 1. 精确全名优先匹配
      const exact = this.get(seg);
      if (
        exact &&
        exact.name !== 'tool_search' &&
        (!exact.profile || exact.profile.includes(this.activeProfile)) &&
        canUseTool(this.currentRole, exact.name)
      ) {
        matched.set(exact.name, exact);
        this.discoveredTools.add(exact.name);
        continue;
      }

      // 2. 关键词 / 自然语言意图加权检索（工具名 3x + searchHint 2x + description 1x）
      const queryTokens = tokenizeToolQuery(seg);
      if (queryTokens.length === 0) continue;

      const scored = candidates
        .map(tool => ({
          tool,
          score: scoreToolMatch(tool, seg.toLowerCase(), queryTokens),
        }))
        .filter(item => item.score > 0)
        .sort((a, b) => b.score - a.score)
        .slice(0, topK);

      for (const { tool } of scored) {
        matched.set(tool.name, tool);
        this.discoveredTools.add(tool.name);
      }
    }

    return Array.from(matched.values());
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
      workspaceRoot: options.workspaceRoot ?? this.workspaceRoot,
      approvalProvider: options.approvalProvider ?? this.approvalProvider,
      approvalTimeoutMs: options.approvalTimeoutMs ?? this.approvalTimeoutMs,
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
          if (options.signal?.aborted) {
            return '[已取消] 任务已中断，跳过工具执行';
          }
          let approvalReason: string | undefined;

          // 1. Bash 风险检测
          if (toolName === 'bash' && input?.command) {
            const risk = classifyBashCommand(input.command);
            if (risk.level === 'dangerous') {
              return `[拒绝执行] 检测到危险操作: ${risk.reason}\n命令: ${input.command}`;
            }
            if (risk.level === 'moderate') {
              if (scope.approvalProvider) {
                approvalReason = `中危 Shell 命令 (${risk.reason}): ${input.command}`;
              } else {
                console.log(`  [安全] ⚠ ${risk.reason}: ${input.command}`);
              }
            }
          }

          // 2. Pre Hook（支持 allow / block / modify / ask）
          if (hookPipeline) {
            const preResult = await hookPipeline.runPre(toolName, input);
            if (preResult.action === 'block') {
              return `[Hook 拦截] ${preResult.reason || '操作被阻止'}`;
            }
            if (preResult.modifiedInput !== undefined) {
              input = preResult.modifiedInput;
            }
            if (preResult.action === 'ask') {
              approvalReason = preResult.reason || `操作 ${toolName} 需要人工审批`;
            }
          }

          // 3. HITL 人工审批（Fail-Closed：未配置审批器或超时/拒绝均阻止执行）
          if (approvalReason && !scope.sessionApprovedTools.has(toolName)) {
            if (!scope.approvalProvider) {
              return `[审批拒绝] ${approvalReason}（当前会话未配置人工审批通道，按安全策略默认拒绝）`;
            }
            const approval = await requestApprovalWithTimeout(
              scope.approvalProvider,
              {
                toolName,
                input,
                reason: approvalReason,
                sessionId: options.sessionId ?? scope.sessionId,
              },
              {
                timeoutMs: scope.approvalTimeoutMs,
                signal: options.signal,
              },
            );
            if (approval.decision === 'deny') {
              return `[人工拒绝] 未获批准执行 ${toolName}（原因: ${approval.reason || approvalReason}）。请调整方案或向用户确认。`;
            }
            if (approval.decision === 'allow-session') {
              scope.sessionApprovedTools.add(toolName);
            }
          }

          const toolSpan = options.trace
            ? await options.trace.startSpan({
                name: toolName,
                kind: 'tool',
                parentSpanId: options.parentSpanId,
                attributes: { sessionId: options.sessionId ?? scope.sessionId, depth: scope.depth },
              })
            : undefined;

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
              workspaceRoot: scope.workspaceRoot,
              trace: options.trace,
              parentSpanId: toolSpan?.spanId ?? options.parentSpanId,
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

            await toolSpan?.end({ status: 'completed', attributes: { outputChars: output.length } });
            return output;
          } catch (err) {
            await toolSpan?.end({ status: 'failed', error: err });
            throw err;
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
      workspaceRoot: init.workspaceRoot ?? this.defaultScope.getWorkspaceRoot(),
      approvalProvider: init.approvalProvider ?? this.defaultScope.getApprovalProvider(),
      ...init,
    });
  }

  setWorkspaceRoot(root: string): void {
    this.defaultScope.setWorkspaceRoot(root);
  }

  getWorkspaceRoot(): string | undefined {
    return this.defaultScope.getWorkspaceRoot();
  }

  setApprovalProvider(provider: ApprovalProvider | undefined, timeoutMs?: number): void {
    this.defaultScope.setApprovalProvider(provider, timeoutMs);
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

  getCatalogDeferredSummary(): string {
    return this.defaultScope.getCatalogDeferredSummary();
  }

  searchTools(query: string, topK?: number): ToolDefinition[] {
    return this.defaultScope.searchTools(query, topK);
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

function formatDeferredLines(deferred: ToolDefinition[]): string {
  if (deferred.length === 0) return '';
  const lines = deferred.map(t => {
    const hint = t.searchHint ? ` — ${t.searchHint}` : '';
    return `  - ${t.name}${hint}`;
  });
  return `\n延迟工具目录（需先调用 tool_search 激活）：\n${lines.join('\n')}`;
}

/**
 * 轻量中英文分词：
 * - 英文/数字按连续词切分（如 `github_issues` → `github`, `issues`）；
 * - 中文同时生成二元组（bigram）和单字，兼顾词级精度与短词召回（如“搜索仓库” → `搜索`, `索仓`, `仓库`, `搜`...）。
 */
function tokenizeToolQuery(text: string): string[] {
  const tokens: string[] = [];
  const lower = text.toLowerCase();
  let asciiBuf = '';
  const cjkChars: string[] = [];

  const flushCjk = () => {
    if (cjkChars.length === 1) {
      tokens.push(cjkChars[0]);
    } else if (cjkChars.length > 1) {
      for (let i = 0; i < cjkChars.length - 1; i++) {
        tokens.push(cjkChars[i] + cjkChars[i + 1]);
      }
      for (const ch of cjkChars) tokens.push(ch);
    }
    cjkChars.length = 0;
  };

  for (const ch of lower) {
    if (/[a-z0-9]/.test(ch)) {
      flushCjk();
      asciiBuf += ch;
    } else if (/[\u4e00-\u9fff]/.test(ch)) {
      if (asciiBuf) {
        tokens.push(asciiBuf);
        asciiBuf = '';
      }
      cjkChars.push(ch);
    } else {
      if (asciiBuf) {
        tokens.push(asciiBuf);
        asciiBuf = '';
      }
      flushCjk();
    }
  }
  if (asciiBuf) tokens.push(asciiBuf);
  flushCjk();

  return Array.from(new Set(tokens));
}

/**
 * 工具相关性打分：
 * - 工具名精确包含整个查询串直接 +10；
 * - 分词命中权重：工具名片段（4x）> 工具名子串（2.5x）> searchHint（1.5x）> description（1x）；
 * - 长度权重：双字/英文词（2）> 中文单字（0.5），抑制单字虚词噪声。
 */
function scoreToolMatch(tool: ToolDefinition, rawQueryLower: string, queryTokens: string[]): number {
  const nameLower = tool.name.toLowerCase();
  const hintLower = (tool.searchHint || '').toLowerCase();
  const descLower = (tool.description || '').toLowerCase();

  let score = 0;
  if (nameLower.includes(rawQueryLower)) score += 10;

  const nameParts = new Set(nameLower.split(/[^a-z0-9]+/).filter(Boolean));

  for (const token of queryTokens) {
    const weight = token.length >= 2 ? 2 : 0.5;
    if (nameParts.has(token)) {
      score += 4 * weight;
    } else if (nameLower.includes(token)) {
      score += 2.5 * weight;
    }
    if (hintLower.includes(token)) {
      score += 1.5 * weight;
    }
    if (descLower.includes(token)) {
      score += 1 * weight;
    }
  }

  return score;
}
