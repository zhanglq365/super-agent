import fs from 'node:fs';
import path from 'node:path';
import { bm25Search, type SearchHit } from './search.js';
import { lintAll, type ValidationReport } from './validator.js';

export type MemoryScope = 'global' | 'user';

export interface MemoryEntry {
  name: string;
  description: string;
  type: 'user' | 'feedback' | 'project' | 'reference';
  content: string;
  filePath: string;
  /** 记忆所属作用域：global（全局项目共享）或 user（用户私有隔离） */
  scope?: MemoryScope;
  lastWriteAt?: number;
  lastReadAt?: number;
}

export interface MemoryScopeOptions {
  /** 当前用户标识；缺省时仅访问全局作用域，确保单机模式 100% 兼容 */
  userId?: string;
  /** 显式覆盖写入作用域；未指定时 user/feedback 自动落入用户私有空间，project/reference 落入全局空间 */
  scope?: MemoryScope;
}

const MEMORY_DIR = '.memory';
const USERS_SUBDIR = 'users';
const INDEX_FILE = 'MEMORY.md';
const MAX_INDEX_LINES = 200;
const MAX_FILE_CHARS = 4000;

/**
 * 清洗 userId 为安全的单层目录名，防止路径穿越（如 `../../other`）。
 */
function sanitizeUserId(userId: string): string {
  const cleaned = userId.trim().replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/^\.+/, '');
  return cleaned || 'anonymous';
}

/**
 * 根据记忆类型与 userId 决定归属作用域：
 * - 个人偏好（user）与纠正反馈（feedback）属于用户私有，隔离到 .memory/users/<userId>/；
 * - 项目知识（project）与外部参考（reference）属于团队共享，写入 .memory/。
 */
function resolveWriteScope(
  type: MemoryEntry['type'],
  options?: MemoryScopeOptions,
): MemoryScope {
  if (!options?.userId) return 'global';
  if (options.scope) return options.scope;
  return type === 'user' || type === 'feedback' ? 'user' : 'global';
}

/**
 * 校验记忆文件名必须为单层安全文件名，防止通过 `../` 越权读写其他用户记忆。
 */
function isSafeMemoryFilename(filename: string): boolean {
  return (
    typeof filename === 'string' &&
    filename.length > 0 &&
    !filename.includes('/') &&
    !filename.includes('\\') &&
    !filename.includes('..') &&
    filename.endsWith('.md') &&
    filename !== INDEX_FILE
  );
}

export class MemoryStore {
  private readonly baseDir: string;

  constructor(baseDir: string = '.') {
    this.baseDir = baseDir;
  }

  private get globalDir(): string {
    return path.join(this.baseDir, MEMORY_DIR);
  }

  private getUserDir(userId: string): string {
    return path.join(this.globalDir, USERS_SUBDIR, sanitizeUserId(userId));
  }

  private ensureDir(dir: string): void {
    if (!fs.existsSync(dir)) {
      fs.mkdirSync(dir, { recursive: true });
    }
    const indexPath = path.join(dir, INDEX_FILE);
    if (!fs.existsSync(indexPath)) {
      fs.writeFileSync(indexPath, '# Memory Index\n', 'utf-8');
    }
  }

  init(options?: MemoryScopeOptions): void {
    this.ensureDir(this.globalDir);
    if (options?.userId) {
      this.ensureDir(this.getUserDir(options.userId));
    }
  }

  save(
    entry: Omit<MemoryEntry, 'filePath' | 'lastWriteAt' | 'lastReadAt' | 'scope'>,
    options?: MemoryScopeOptions,
  ): string {
    const scope = resolveWriteScope(entry.type, options);
    const targetDir = scope === 'user' && options?.userId
      ? this.getUserDir(options.userId)
      : this.globalDir;

    this.ensureDir(targetDir);

    const slug = entry.name
      .toLowerCase()
      .replace(/[^a-z0-9\u4e00-\u9fff]+/g, '-')
      .replace(/^-|-$/g, '') || 'entry';
    const filename = `${entry.type}_${slug}.md`;
    const filePath = path.join(targetDir, filename);
    const now = Date.now();

    const fileContent = [
      '---',
      `name: ${entry.name}`,
      `description: ${entry.description}`,
      `type: ${entry.type}`,
      `scope: ${scope}`,
      `lastWriteAt: ${now}`,
      `lastReadAt: ${now}`,
      '---',
      '',
      entry.content,
    ].join('\n');

    this.atomicWrite(filePath, fileContent);
    this.updateIndex(targetDir, entry.name, filename, entry.description);
    return filename;
  }

  private atomicWrite(targetPath: string, content: string): void {
    const tmpPath = `${targetPath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 6)}.tmp`;
    fs.writeFileSync(tmpPath, content, 'utf-8');
    fs.renameSync(tmpPath, targetPath);
  }

  private updateIndex(dir: string, name: string, filename: string, description: string): void {
    const indexPath = path.join(dir, INDEX_FILE);
    const indexContent = fs.readFileSync(indexPath, 'utf-8');
    const lines = indexContent.split('\n');

    const existingIdx = lines.findIndex(l => l.includes(`(${filename})`));
    const newLine = `- [${name}](${filename}) — ${description}`;

    if (existingIdx >= 0) {
      lines[existingIdx] = newLine;
    } else {
      if (lines.length >= MAX_INDEX_LINES) {
        console.log(`[memory] 索引已达 ${MAX_INDEX_LINES} 行上限，移除最早的条目`);
        const firstEntry = lines.findIndex(l => l.startsWith('- '));
        if (firstEntry >= 0) lines.splice(firstEntry, 1);
      }
      lines.push(newLine);
    }

    this.atomicWrite(indexPath, lines.join('\n'));
  }

  private listInDir(dir: string, scope: MemoryScope): MemoryEntry[] {
    if (!fs.existsSync(dir)) return [];
    const entries: MemoryEntry[] = [];
    const files = fs.readdirSync(dir)
      .filter(f => f.endsWith('.md') && f !== INDEX_FILE);

    for (const file of files) {
      const filePath = path.join(dir, file);
      if (!fs.statSync(filePath).isFile()) continue;
      const raw = fs.readFileSync(filePath, 'utf-8');
      const parsed = this.parseFrontmatter(raw);
      if (parsed) {
        entries.push({ ...parsed, scope, filePath });
      }
    }
    return entries;
  }

  /**
   * 列出当前可见记忆：
   * - 无 userId：返回全局记忆；
   * - 有 userId：聚合全局共享记忆 + 该用户私有记忆，严格隔离其他用户的私有空间。
   */
  list(options?: MemoryScopeOptions): MemoryEntry[] {
    this.init(options);
    if (options?.scope === 'user' && options.userId) {
      return this.listInDir(this.getUserDir(options.userId), 'user');
    }
    if (options?.scope === 'global' || !options?.userId) {
      return this.listInDir(this.globalDir, 'global');
    }
    return [
      ...this.listInDir(this.globalDir, 'global'),
      ...this.listInDir(this.getUserDir(options.userId), 'user'),
    ];
  }

  search(query: string, topK = 5, options?: MemoryScopeOptions): SearchHit[] {
    return bm25Search(this.list(options), query, topK);
  }

  loadIndex(options?: MemoryScopeOptions): string {
    this.init(options);
    const globalRaw = fs.readFileSync(path.join(this.globalDir, INDEX_FILE), 'utf-8');
    let combined = globalRaw;

    if (options?.userId) {
      const userIndexPath = path.join(this.getUserDir(options.userId), INDEX_FILE);
      if (fs.existsSync(userIndexPath)) {
        const userRaw = fs.readFileSync(userIndexPath, 'utf-8').trim();
        if (userRaw && userRaw !== '# Memory Index') {
          combined += `\n\n## User Scope (${sanitizeUserId(options.userId)})\n${userRaw.replace(/^# Memory Index\n?/, '')}`;
        }
      }
    }

    return combined.length > MAX_FILE_CHARS ? combined.slice(0, MAX_FILE_CHARS) + '\n...(已截断)' : combined;
  }

  loadFile(filename: string, options?: MemoryScopeOptions): string | null {
    if (!isSafeMemoryFilename(filename)) return null;

    // 优先查当前用户私有目录，再回退全局共享目录
    const dirs = options?.userId
      ? [this.getUserDir(options.userId), this.globalDir]
      : [this.globalDir];

    for (const dir of dirs) {
      const filePath = path.join(dir, filename);
      if (fs.existsSync(filePath)) {
        this.touchReadAt(filePath);
        const raw = fs.readFileSync(filePath, 'utf-8');
        return raw.length > MAX_FILE_CHARS ? raw.slice(0, MAX_FILE_CHARS) + '\n...(已截断)' : raw;
      }
    }
    return null;
  }

  private touchReadAt(filePath: string): void {
    const raw = fs.readFileSync(filePath, 'utf-8');
    const now = Date.now();
    let updated: string;
    if (/^lastReadAt:.*$/m.test(raw)) {
      updated = raw.replace(/^lastReadAt:.*$/m, `lastReadAt: ${now}`);
    } else {
      updated = raw.replace(/^---\n/, `---\nlastReadAt: ${now}\n`);
    }
    this.atomicWrite(filePath, updated);
  }

  delete(filename: string, options?: MemoryScopeOptions): boolean {
    if (!isSafeMemoryFilename(filename)) return false;

    const dirs = options?.userId
      ? [this.getUserDir(options.userId), this.globalDir]
      : [this.globalDir];

    for (const dir of dirs) {
      const filePath = path.join(dir, filename);
      if (!fs.existsSync(filePath)) continue;
      fs.unlinkSync(filePath);

      const indexPath = path.join(dir, INDEX_FILE);
      if (fs.existsSync(indexPath)) {
        const indexContent = fs.readFileSync(indexPath, 'utf-8');
        const lines = indexContent.split('\n').filter(l => !l.includes(`(${filename})`));
        fs.writeFileSync(indexPath, lines.join('\n'), 'utf-8');
      }
      return true;
    }
    return false;
  }

  lint(options?: MemoryScopeOptions): ValidationReport[] {
    return lintAll(this.list(options), this.baseDir);
  }

  buildPromptSection(options?: MemoryScopeOptions): string {
    this.init(options);
    const index = this.loadIndex(options);
    const entries = this.list(options);

    if (entries.length === 0) {
      return '[记忆系统] 当前没有存储任何记忆。你可以使用 memory 工具来保存重要信息。';
    }

    const scopeNote = options?.userId
      ? `（作用域: global + user:${sanitizeUserId(options.userId)}）`
      : '';

    const lines = [
      `[记忆系统] 共 ${entries.length} 条记忆${scopeNote}`,
      '',
      '记忆索引：',
      index,
      '',
      '使用 memory 工具的 read 操作来读取具体记忆内容；用 search 做 BM25 搜索；用 lint 检查记忆库健康度。',
      '',
      '记忆使用原则：',
      '- 记忆是线索，不是事实——使用前先用工具验证（read_file、grep 确认路径和内容是否还存在）',
      '- 不存代码能推导的（技术栈、目录结构）、git 能查的（谁改了什么）、文档已经写了的',
      '- 只存对话中出现的、其他地方推导不出来的信息（用户偏好、纠正反馈、项目决策、外部资源）',
    ];
    return lines.join('\n');
  }

  private parseFrontmatter(raw: string): Omit<MemoryEntry, 'filePath' | 'scope'> | null {
    const match = raw.match(/^---\n([\s\S]*?)\n---\n([\s\S]*)$/);
    if (!match) return null;

    const meta: Record<string, string> = {};
    for (const line of match[1].split('\n')) {
      const idx = line.indexOf(':');
      if (idx > 0) {
        meta[line.slice(0, idx).trim()] = line.slice(idx + 1).trim();
      }
    }

    const validTypes = ['user', 'feedback', 'project', 'reference'];
    if (!meta.name || !meta.type || !validTypes.includes(meta.type)) return null;

    return {
      name: meta.name,
      description: meta.description || '',
      type: meta.type as MemoryEntry['type'],
      content: match[2].trim(),
      lastWriteAt: meta.lastWriteAt ? Number(meta.lastWriteAt) : undefined,
      lastReadAt: meta.lastReadAt ? Number(meta.lastReadAt) : undefined,
    };
  }
}

/**
 * 从 sessionId 推导出用户记忆作用域标识：
 * - 飞书/通道会话格式 `<channel>:<channelId>:<senderId>` → 返回 `senderId`；
 * - 显式用户会话格式 `user:<userId>` → 返回 `userId`；
 * - 默认单机 CLI 会话 `'default'` 或空值 → 返回 undefined（走全局目录）。
 */
export function extractUserIdFromSession(sessionId?: string): string | undefined {
  if (!sessionId || sessionId === 'default') return undefined;
  const parts = sessionId.split(':');
  if (parts.length >= 3 && parts[parts.length - 1]) {
    return parts[parts.length - 1];
  }
  if (parts.length === 2 && parts[0] === 'user' && parts[1]) {
    return parts[1];
  }
  return undefined;
}
