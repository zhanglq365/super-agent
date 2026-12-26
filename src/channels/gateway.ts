import type { ChannelDefinition, IncomingMessage, OutgoingMessage } from './types.js';
import type { ToolRegistry } from '../tools/registry.js';
import type { SystemPromptBuildContext } from '../agents/spawn.js';
import type { Role } from '../security/roles.js';
import type { UsageTracker } from '../usage/tracker.js';
import { SessionManager } from '../session/manager.js';
import { createTurnRunner, type TurnRunner } from '../runtime/turn-runner.js';

export interface GatewayOptions {
  model: any;
  registry: ToolRegistry;
  buildSystem: (ctx?: SystemPromptBuildContext) => string;
  sessionManager?: SessionManager;
  /** 可选统一 TurnRunner（未传时内部自动构建） */
  turnRunner?: TurnRunner;
  baseDir?: string;
  traceDir?: string;
  enableTrace?: boolean;
  defaultRole?: Role;
  persistSessions?: boolean;
  tracker?: UsageTracker;
  silent?: boolean;
  dedupTtlMs?: number;
  maxDedupEntries?: number;
}

const DEFAULT_DEDUP_TTL_MS = 10 * 60 * 1000;
const DEFAULT_MAX_DEDUP_ENTRIES = 1000;

export class ChannelGateway {
  private channels = new Map<string, ChannelDefinition>();
  private readonly sessionManager: SessionManager;
  private readonly turnRunner: TurnRunner;
  private readonly seenMessages = new Map<string, number>();
  private readonly options: GatewayOptions;

  constructor(options: GatewayOptions) {
    this.options = options;
    this.sessionManager =
      options.turnRunner?.sessionManager ??
      options.sessionManager ??
      new SessionManager({
        registry: options.registry,
        baseDir: options.baseDir ?? '.',
        defaultRole: options.defaultRole,
        persist: options.persistSessions ?? true,
      });
    this.turnRunner =
      options.turnRunner ??
      createTurnRunner({
        model: options.model,
        registry: options.registry,
        sessionManager: this.sessionManager,
        buildSystem: options.buildSystem,
        tracker: options.tracker,
        traceDir: options.traceDir,
        enableTrace: options.enableTrace ?? false,
      });
  }

  register(channel: ChannelDefinition): void {
    this.channels.set(channel.name, channel);

    channel.onMessage?.((msg: IncomingMessage) => {
      void this.dispatchMessage(channel.name, msg);
    });
  }

  async startAll(): Promise<void> {
    for (const [name, ch] of this.channels) {
      try {
        await ch.start();
        if (!this.options.silent) console.log(`  [gateway] ✓ ${name} 已启动`);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        console.error(`  [gateway] ✗ ${name} 启动失败: ${msg}`);
      }
    }
  }

  async stopAll(): Promise<void> {
    for (const [, ch] of this.channels) {
      await ch.stop();
    }
  }

  getSessionManager(): SessionManager {
    return this.sessionManager;
  }

  private isDuplicate(channelName: string, messageId?: string): boolean {
    if (!messageId) return false;

    const now = Date.now();
    const ttl = this.options.dedupTtlMs ?? DEFAULT_DEDUP_TTL_MS;
    const maxEntries = this.options.maxDedupEntries ?? DEFAULT_MAX_DEDUP_ENTRIES;
    const key = `${channelName}:${messageId}`;

    const prevTs = this.seenMessages.get(key);
    if (prevTs !== undefined && now - prevTs < ttl) {
      return true;
    }

    if (this.seenMessages.size >= maxEntries) {
      for (const [k, ts] of this.seenMessages) {
        if (now - ts >= ttl) this.seenMessages.delete(k);
      }
      if (this.seenMessages.size >= maxEntries) {
        const oldestKey = this.seenMessages.keys().next().value;
        if (oldestKey) this.seenMessages.delete(oldestKey);
      }
    }

    this.seenMessages.set(key, now);
    return false;
  }

  /**
   * 处理单条入站消息：
   * 1. 基于 messageId 幂等去重（防止 Webhook/WS 重试导致重复执行）
   * 2. 委托给统一 TurnRunner（自动完成护栏、FinOps、串行队列、Compaction 游标持久化与降级）
   * 3. 将回复路由回对应 Channel
   */
  async dispatchMessage(channelName: string, msg: IncomingMessage): Promise<boolean> {
    if (this.isDuplicate(channelName, msg.messageId)) {
      if (!this.options.silent) {
        console.log(`  [${channelName}] 忽略重复投递消息: ${msg.messageId}`);
      }
      return false;
    }

    const sessionKey = `${channelName}:${msg.channelId}:${msg.senderId}`;
    if (!this.options.silent) {
      console.log(`\n  [${channelName}] ${msg.senderName}: ${msg.text}`);
    }

    const result = await this.turnRunner.runTurn({
      sessionId: sessionKey,
      input: msg.text,
      channel: channelName,
      tag: `[${sessionKey}]`,
      silent: this.options.silent,
      enableTrace: this.options.enableTrace,
    });

    if (result.status === 'failed' || result.status === 'rejected' || result.status === 'rate_limited') {
      console.error(`  [${channelName}] 会话 ${sessionKey} 处理失败: ${result.error || result.status}`);
      return false;
    }

    if (result.replyText) {
      const channel = this.channels.get(channelName);
      if (channel) {
        const outgoing: OutgoingMessage = {
          channelId: msg.channelId,
          recipientId: msg.senderId,
          text: result.replyText,
        };
        await channel.send(outgoing);
        if (!this.options.silent) {
          console.log(
            `  [${channelName}] → ${result.replyText.slice(0, 80)}${result.replyText.length > 80 ? '...' : ''}`,
          );
        }
      }
    }

    return true;
  }

  list(): Array<{ name: string; description: string }> {
    return Array.from(this.channels.values()).map(ch => ({
      name: ch.name,
      description: ch.description,
    }));
  }
}
