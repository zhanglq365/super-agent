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
}

export interface SessionManagerOptions {
  registry: ToolRegistry;
  baseDir?: string;
  defaultRole?: Role;
  persist?: boolean;
  contextGuardConfig?: Partial<ContextGuardConfig>;
}

export class SessionManager {
  private sessions = new Map<string, ManagedSession>();
  private readonly queue = new KeyedSerialQueue();
  private readonly registry: ToolRegistry;
  private readonly baseDir: string;
  private readonly defaultRole?: Role;
  private readonly persist: boolean;
  private readonly contextGuardConfig?: Partial<ContextGuardConfig>;

  constructor(options: SessionManagerOptions) {
    this.registry = options.registry;
    this.baseDir = options.baseDir ?? '.';
    this.defaultRole = options.defaultRole;
    this.persist = options.persist ?? true;
    this.contextGuardConfig = options.contextGuardConfig;
  }

  getOrCreate(sessionId: string, role?: Role): ManagedSession {
    let session = this.sessions.get(sessionId);
    if (session) return session;

    const store = this.persist ? new SessionStore(sessionId, this.baseDir) : undefined;
    const loaded = store ? store.loadState() : { entries: [] };
    const messages: ModelMessage[] = [];
    const timestamps = new Map<number, number>();

    loaded.entries.forEach((entry, idx) => {
      messages.push(entry.message);
      const parsedTs = Date.parse(entry.timestamp);
      timestamps.set(idx, Number.isNaN(parsedTs) ? Date.now() : parsedTs);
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
    };
    this.sessions.set(sessionId, session);
    return session;
  }

  get(sessionId: string): ManagedSession | undefined {
    return this.sessions.get(sessionId);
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
