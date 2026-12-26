import type { ModelMessage } from 'ai';
import type { Role } from '../security/roles.js';
import type { ToolRegistry, SessionToolScope } from '../tools/registry.js';
import { ContextGuard, type ContextGuardConfig } from '../context/guard.js';
import { SessionStore } from './store.js';

/**
 * 按 Key 隔离的异步串行队列（Per-Session Mailbox）：
 * - 同一 key（如同一飞书用户的会话）严格按 FIFO 顺序串行执行，避免并发篡改 messages[] 引发协议错乱；
 * - 不同 key 之间完全并行互不阻塞；
 * - 队列空闲后自动清理 Map 条目，防止长期运行内存泄漏。
 */
export class KeyedSerialQueue {
  private tails = new Map<string, Promise<void>>();

  async enqueue<T>(key: string, task: () => Promise<T>): Promise<T> {
    const prev = this.tails.get(key) ?? Promise.resolve();
    let release!: () => void;
    const gate = new Promise<void>(resolve => {
      release = resolve;
    });
    const tail = prev.then(() => gate);
    this.tails.set(key, tail);

    await prev;
    try {
      return await task();
    } finally {
      release();
      if (this.tails.get(key) === tail) {
        this.tails.delete(key);
      }
    }
  }

  has(key: string): boolean {
    return this.tails.has(key);
  }

  get activeKeyCount(): number {
    return this.tails.size;
  }
}

export interface ManagedSession {
  readonly sessionId: string;
  readonly store?: SessionStore;
  readonly toolScope: SessionToolScope;
  readonly contextGuard: ContextGuard;
  messages: ModelMessage[];
  readonly timestamps: Map<number, number>;
  activeAbort?: AbortController;
  lastAccessedAt: number;
}

export interface SessionManagerOptions {
  registry: ToolRegistry;
  baseDir?: string;
  defaultRole?: Role;
  persist?: boolean;
  contextGuardConfig?: Partial<ContextGuardConfig>;
  /** 内存最多驻留的会话数（默认 500；超出后按 LRU 淘汰空闲会话，持久化会话下次自动从磁盘恢复） */
  maxSessions?: number;
  /** 空闲会话内存 TTL（毫秒，默认 30 分钟；0 表示不按时间淘汰） */
  sessionTtlMs?: number;
}

const DEFAULT_MAX_SESSIONS = 500;
const DEFAULT_SESSION_TTL_MS = 30 * 60 * 1000;

export class SessionManager {
  private sessions = new Map<string, ManagedSession>();
  private readonly queue = new KeyedSerialQueue();
  private readonly registry: ToolRegistry;
  private readonly baseDir: string;
  private readonly defaultRole?: Role;
  private readonly persist: boolean;
  private readonly contextGuardConfig?: Partial<ContextGuardConfig>;
  private readonly maxSessions: number;
  private readonly sessionTtlMs: number;

  constructor(options: SessionManagerOptions) {
    this.registry = options.registry;
    this.baseDir = options.baseDir ?? '.';
    this.defaultRole = options.defaultRole;
    this.persist = options.persist ?? true;
    this.contextGuardConfig = options.contextGuardConfig;
    this.maxSessions = options.maxSessions ?? DEFAULT_MAX_SESSIONS;
    this.sessionTtlMs = options.sessionTtlMs ?? DEFAULT_SESSION_TTL_MS;
  }

  private touch(sessionId: string, session: ManagedSession, now = Date.now()): void {
    session.lastAccessedAt = now;
    // 通过 delete + set 维护 Map 的 LRU 顺序（头部最久未访问，尾部最新访问）
    this.sessions.delete(sessionId);
    this.sessions.set(sessionId, session);
  }

  /**
   * 淘汰超期或超出容量上限的空闲会话（绝不驱逐正在队列中或运行中的会话）。
   */
  evictIdleSessions(now = Date.now()): number {
    let evicted = 0;
    const canEvict = (id: string, s: ManagedSession) =>
      !s.activeAbort && !this.queue.has(id);

    if (this.sessionTtlMs > 0) {
      for (const [id, session] of this.sessions) {
        if (now - session.lastAccessedAt >= this.sessionTtlMs && canEvict(id, session)) {
          this.sessions.delete(id);
          evicted++;
        }
      }
    }

    if (this.maxSessions > 0 && this.sessions.size > this.maxSessions) {
      for (const [id, session] of this.sessions) {
        if (this.sessions.size <= this.maxSessions) break;
        if (canEvict(id, session)) {
          this.sessions.delete(id);
          evicted++;
        }
      }
    }

    return evicted;
  }

  getOrCreate(sessionId: string, role?: Role, now = Date.now()): ManagedSession {
    let session = this.sessions.get(sessionId);
    if (session) {
      this.touch(sessionId, session, now);
      return session;
    }

    this.evictIdleSessions(now);

    const store = this.persist ? new SessionStore(sessionId, this.baseDir) : undefined;
    const loaded = store ? store.loadState() : { entries: [] };
    const messages: ModelMessage[] = [];
    const timestamps = new Map<number, number>();

    loaded.entries.forEach((entry, idx) => {
      messages.push(entry.message);
      const parsedTs = Date.parse(entry.timestamp);
      timestamps.set(idx, Number.isNaN(parsedTs) ? now : parsedTs);
    });

    const toolScope = this.registry.createScope({
      sessionId,
      role: role ?? this.defaultRole,
    });
    const contextGuard = new ContextGuard(this.contextGuardConfig, loaded.lastSummary ?? '');

    session = {
      sessionId,
      store,
      toolScope,
      contextGuard,
      messages,
      timestamps,
      lastAccessedAt: now,
    };
    this.sessions.set(sessionId, session);
    this.evictIdleSessions(now);
    return session;
  }

  get(sessionId: string): ManagedSession | undefined {
    return this.sessions.get(sessionId);
  }

  get sessionCount(): number {
    return this.sessions.size;
  }

  async runExclusive<T>(
    sessionId: string,
    fn: (session: ManagedSession) => Promise<T>,
  ): Promise<T> {
    return this.queue.enqueue(sessionId, async () => {
      const session = this.getOrCreate(sessionId);
      return fn(session);
    });
  }

  abort(sessionId: string): boolean {
    const session = this.sessions.get(sessionId);
    if (!session?.activeAbort) return false;
    session.activeAbort.abort();
    return true;
  }

  get activeQueueCount(): number {
    return this.queue.activeKeyCount;
  }
}
