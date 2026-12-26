import type { ModelMessage } from 'ai';
import type { ChannelDefinition, IncomingMessage, OutgoingMessage } from './types.js';
import type { ToolRegistry } from '../tools/registry.js';
import type { SystemPromptBuildContext } from '../agents/spawn.js';
import type { Role } from '../security/roles.js';
import type { UsageTracker } from '../usage/tracker.js';
import { SessionManager } from '../session/manager.js';
import { agentLoop } from '../agent/loop.js';
import { LocalTraceRecorder } from '../trace/recorder.js';
import { runWithLogContext } from '../observability/logger.js';

export interface GatewayOptions {
  model: any;
  registry: ToolRegistry;
  buildSystem: (ctx?: SystemPromptBuildContext) => string;
  sessionManager?: SessionManager;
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
  private readonly seenMessages = new Map<string, number>();
  private readonly options: GatewayOptions;

  constructor(options: GatewayOptions) {
    this.options = options;
    this.sessionManager =
      options.sessionManager ??
      new SessionManager({
        registry: options.registry,
        baseDir: options.baseDir ?? '.',
        defaultRole: options.defaultRole,
        persist: options.persistSessions ?? true,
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
   * 2. 基于 sessionKey 进入串行队列（同用户顺序排队，不同用户并行）
   * 3. 使用独立的 SessionToolScope、LoopDetector 与 SessionStore 持久化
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

    try {
      await this.sessionManager.runExclusive(sessionKey, async (session) => {
        const userMsg: ModelMessage = { role: 'user', content: msg.text };
        session.messages.push(userMsg);
        session.timestamps.set(session.messages.length - 1, Date.now());
        session.store?.append(userMsg);

        const system = this.options.buildSystem({
          scope: session.toolScope,
          sessionId: sessionKey,
          messageCount: session.messages.length,
        });

        // 持久化游标：若本轮中途触发 compaction，keptMessages 已随检查点落盘，
        // 游标前移至 keptMessages.length 可防止本轮结束时重复写入同一批消息。
        let persistedCursor = session.messages.length;
        const ac = new AbortController();
        session.activeAbort = ac;
        const trace = this.options.enableTrace
          ? await LocalTraceRecorder.start({
              directory: this.options.traceDir,
              sessionId: sessionKey,
              model: this.options.model?.modelId || 'unknown',
              channel: channelName,
            })
          : undefined;

        try {
          await runWithLogContext(
            { traceId: trace?.traceId, sessionId: sessionKey, channel: channelName },
            async () => {
              await agentLoop(
                this.options.model,
                session.toolScope,
                session.messages,
                system,
                {
                  tracker: this.options.tracker,
                  trace,
                  tag: `[${sessionKey}]`,
                  signal: ac.signal,
                  sessionId: sessionKey,
                  silent: this.options.silent,
                  timestamps: session.timestamps,
                  contextGuard: session.contextGuard,
                  onCompaction: ({ summary, keptMessages }) => {
                    session.store?.appendCompaction(summary, keptMessages);
                    persistedCursor = keptMessages.length;
                  },
                },
              );
            },
          );
          await trace?.finish('completed');
        } catch (err) {
          await trace?.finish('failed', err);
          throw err;
        } finally {
          if (session.activeAbort === ac) {
            session.activeAbort = undefined;
          }
        }

        const newMessages = session.messages.slice(persistedCursor);
        session.store?.appendAll(newMessages);

        const lastMsg = session.messages[session.messages.length - 1];
        let replyText = '';
        if (lastMsg && lastMsg.role === 'assistant') {
          const content = lastMsg.content;
          if (typeof content === 'string') {
            replyText = content;
          } else if (Array.isArray(content)) {
            replyText = content
              .filter((c: any) => c.type === 'text')
              .map((c: any) => c.text)
              .join('');
          }
        }

        if (replyText) {
          const channel = this.channels.get(channelName);
          if (channel) {
            const outgoing: OutgoingMessage = {
              channelId: msg.channelId,
              recipientId: msg.senderId,
              text: replyText,
            };
            await channel.send(outgoing);
            if (!this.options.silent) {
              console.log(`  [${channelName}] → ${replyText.slice(0, 80)}${replyText.length > 80 ? '...' : ''}`);
            }
          }
        }
      });
      return true;
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : String(err);
      console.error(`  [${channelName}] 会话 ${sessionKey} 处理失败: ${errMsg}`);
      return false;
    }
  }

  list(): Array<{ name: string; description: string }> {
    return Array.from(this.channels.values()).map(ch => ({
      name: ch.name,
      description: ch.description,
    }));
  }
}
