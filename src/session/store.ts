import { existsSync, mkdirSync, readFileSync, appendFileSync } from 'node:fs';
import { join } from 'node:path';
import type { ModelMessage } from 'ai';

const SESSION_DIR = '.sessions';

export interface SessionEntry {
  type: 'message';
  timestamp: string;
  message: ModelMessage;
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
    const entry: SessionEntry = {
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

  loadEntries(): SessionEntry[] {
    if (!existsSync(this.filePath)) return [];
    const content = readFileSync(this.filePath, 'utf-8').trim();
    if (!content) return [];

    const entries: SessionEntry[] = [];
    for (const line of content.split('\n')) {
      if (!line.trim()) continue;
      try {
        const entry: SessionEntry = JSON.parse(line);
        if (entry.type === 'message' && entry.message) {
          entries.push(entry);
        }
      } catch {
        /* skip malformed lines */
      }
    }
    return entries;
  }

  load(): ModelMessage[] {
    return this.loadEntries().map(e => e.message);
  }

  exists(): boolean {
    return existsSync(this.filePath);
  }
}
