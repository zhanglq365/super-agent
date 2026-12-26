import { AsyncLocalStorage } from 'node:async_hooks';

export type LogLevel = 'debug' | 'info' | 'warn' | 'error';

export interface LogContext {
  traceId?: string;
  runId?: string;
  sessionId?: string;
  spanId?: string;
  channel?: string;
}

export interface LogEntry {
  ts: string;
  level: LogLevel;
  event: string;
  traceId?: string;
  runId?: string;
  sessionId?: string;
  spanId?: string;
  channel?: string;
  [key: string]: unknown;
}

const LEVEL_PRIORITY: Record<LogLevel, number> = {
  debug: 10,
  info: 20,
  warn: 30,
  error: 40,
};

const SECRET_KEY_RE = /api[-_]?key|token|secret|password|authorization/i;

/**
 * 递归脱敏日志字段，防止 API Key、Bearer Token 或用户凭证意外落入结构化日志。
 */
function sanitizeLogValue(value: unknown, key = ''): unknown {
  if (SECRET_KEY_RE.test(key)) return '[REDACTED]';
  if (value instanceof Error) {
    return { name: value.name, message: value.message };
  }
  if (Array.isArray(value)) {
    return value.map(item => sanitizeLogValue(item));
  }
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = sanitizeLogValue(v, k);
    }
    return out;
  }
  return value;
}

/**
 * 基于 Node.js 原生 AsyncLocalStorage 的上下文透传容器：
 * 只要在请求入口调用 runWithLogContext({ traceId, sessionId, runId }, fn)，
 * 整条异步调用链（agentLoop → Tool → Sub-Agent → RAG）的所有日志都会自动带上关联字段，
 * 无需层层手动透传 logger 参数。
 */
const logContextStorage = new AsyncLocalStorage<LogContext>();

export function runWithLogContext<T>(ctx: LogContext, fn: () => T): T {
  const parent = logContextStorage.getStore();
  return logContextStorage.run({ ...parent, ...ctx }, fn);
}

export function getLogContext(): LogContext {
  return logContextStorage.getStore() ?? {};
}

export interface StructuredLoggerOptions {
  minLevel?: LogLevel;
  format?: 'json' | 'pretty';
  silent?: boolean;
  sink?: (line: string, entry: LogEntry) => void;
}

export class StructuredLogger {
  private minLevel: LogLevel;
  private format: 'json' | 'pretty';
  private silent: boolean;
  private sink: (line: string, entry: LogEntry) => void;

  constructor(options: StructuredLoggerOptions = {}) {
    this.minLevel = options.minLevel ?? (process.env.LOG_LEVEL as LogLevel) ?? 'info';
    this.format = options.format ?? (process.env.LOG_FORMAT === 'pretty' ? 'pretty' : 'json');
    this.silent = options.silent ?? false;
    this.sink = options.sink ?? ((line) => {
      process.stderr.write(line + '\n');
    });
  }

  configure(options: Partial<StructuredLoggerOptions>): void {
    if (options.minLevel !== undefined) this.minLevel = options.minLevel;
    if (options.format !== undefined) this.format = options.format;
    if (options.silent !== undefined) this.silent = options.silent;
    if (options.sink !== undefined) this.sink = options.sink;
  }

  log(level: LogLevel, event: string, fields: Record<string, unknown> = {}): void {
    if (this.silent) return;
    if (LEVEL_PRIORITY[level] < LEVEL_PRIORITY[this.minLevel]) return;

    const ctx = getLogContext();
    const safeFields = sanitizeLogValue(fields) as Record<string, unknown>;
    const entry: LogEntry = {
      ts: new Date().toISOString(),
      level,
      event,
      ...ctx,
      ...safeFields,
    };

    const line =
      this.format === 'json'
        ? JSON.stringify(entry)
        : `[${entry.ts}] ${level.toUpperCase()} ${event}${ctx.traceId ? ` trace=${ctx.traceId}` : ''} ${JSON.stringify(safeFields)}`;

    this.sink(line, entry);
  }

  debug(event: string, fields?: Record<string, unknown>): void {
    this.log('debug', event, fields);
  }

  info(event: string, fields?: Record<string, unknown>): void {
    this.log('info', event, fields);
  }

  warn(event: string, fields?: Record<string, unknown>): void {
    this.log('warn', event, fields);
  }

  error(event: string, fields?: Record<string, unknown>): void {
    this.log('error', event, fields);
  }
}

export const logger = new StructuredLogger();
