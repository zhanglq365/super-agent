import { existsSync, mkdirSync, readFileSync, appendFileSync } from 'node:fs';
import { join } from 'node:path';
import type { ModelMessage } from 'ai';

const SESSION_DIR = '.sessions';

export interface MessageSessionEntry {
  type: 'message';
  timestamp: string;
  message: ModelMessage;
}

export interface CompactionSessionEntry {
  type: 'compaction';
  timestamp: string;
  summary: string;
  keptMessages: ModelMessage[];
}

export type SessionEntry = MessageSessionEntry | CompactionSessionEntry;

export interface LoadedSessionState {
  entries: MessageSessionEntry[];
  lastSummary?: string;
}

export function sanitizeSessionId(sessionId: string): string {
  return sessionId.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 120) || 'default';
}

export class SessionStore {
  private readonly dir: string;
  private readonly safeId: string;

  constructor(sessionId: string = 'default', baseDir: string = '.') {
    this.safeId = sanitizeSessionId(sessionId);
    this.dir = join(baseDir, SESSION_DIR);
    if (!existsSync(this.dir)) {
      mkdirSync(this.dir, { recursive: true });
    }
  }

  private get filePath(): string {
    return join(this.dir, `${this.safeId}.jsonl`);
  }

  append(message: ModelMessage): void {
    const entry: MessageSessionEntry = {
      type: 'message',
      timestamp: new Date().toISOString(),
      message,
    };
    appendFileSync(this.filePath, JSON.stringify(entry) + '\n', 'utf-8');
  }

  appendAll(messages: ModelMessage[]): void {
    for (const msg of messages) {
      this.append(msg);
    }
  }

  /**
   * 追加一条压缩检查点记录（Append-Only Crash-Safe Checkpoint）：
   * 保留历史审计轨迹不覆写原文件；下次恢复会话时直接从最新 compaction 切点加载，避免重读几千条旧消息撑爆上下文。
   */
  appendCompaction(summary: string, keptMessages: ModelMessage[]): void {
    const entry: CompactionSessionEntry = {
      type: 'compaction',
      timestamp: new Date().toISOString(),
      summary,
      keptMessages,
    };
    appendFileSync(this.filePath, JSON.stringify(entry) + '\n', 'utf-8');
  }

  /**
   * 顺序回放 JSONL 日志恢复会话状态：
   * - 遇到普通 `message` 记录时追加到 `activeEntries`；
   * - 遇到 `compaction` 检查点时，以 `keptMessages` 重置 `activeEntries` 并更新 `lastSummary`，
   *   使恢复后的上下文直接从最新压缩断点继续，同时磁盘上的完整历史依然保留供审计。
   * - 遇到进程异常退出产生的损坏 JSON 行则跳过，保证恢复鲁棒性。
   */
  loadState(): LoadedSessionState {
    if (!existsSync(this.filePath)) return { entries: [] };
    const content = readFileSync(this.filePath, 'utf-8').trim();
    if (!content) return { entries: [] };

    let activeEntries: MessageSessionEntry[] = [];
    let lastSummary: string | undefined;

    for (const line of content.split('\n')) {
      if (!line.trim()) continue;
      try {
        const entry: SessionEntry = JSON.parse(line);
        if (entry.type === 'message' && entry.message) {
          activeEntries.push(entry);
        } else if (entry.type === 'compaction' && Array.isArray(entry.keptMessages)) {
          lastSummary = entry.summary;
          activeEntries = entry.keptMessages.map(msg => ({
            type: 'message' as const,
            timestamp: entry.timestamp,
            message: msg,
          }));
        }
      } catch {
        /* skip malformed lines */
      }
    }

    return { entries: activeEntries, lastSummary };
  }

  loadEntries(): MessageSessionEntry[] {
    return this.loadState().entries;
  }

  load(): ModelMessage[] {
    return this.loadState().entries.map(e => e.message);
  }

  exists(): boolean {
    return existsSync(this.filePath);
  }
}
