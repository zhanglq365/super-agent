import fs from 'node:fs/promises';
import { dirname, extname, join, relative } from 'node:path';
import fg from 'fast-glob';
import type { ToolDefinition, ToolExecutionContext } from './registry.js';
import { isSensitivePath, resolveWorkspacePath } from '../security/sandbox.js';

const DEFAULT_READ_LIMIT = 200;
const MAX_READ_LIMIT = 2000;
const MAX_GREP_MATCHES = 50;
const SKIP_DIRS = new Set(['node_modules', '.git', 'dist', '.tmp']);
const BINARY_EXTS = new Set([
  '.png', '.jpg', '.jpeg', '.gif', '.webp', '.ico',
  '.woff', '.woff2', '.ttf', '.eot',
  '.pdf', '.zip', '.tar', '.gz', '.db', '.db-wal', '.db-shm', '.lock',
]);

function getWorkspaceRoot(ctx?: ToolExecutionContext): string | undefined {
  return ctx?.workspaceRoot;
}

export const readFileTool: ToolDefinition = {
  name: 'read_file',
  description: '读取工作区内指定文件的内容（带行号，支持 offset/limit 分页读取大文件）',
  parameters: {
    type: 'object',
    properties: {
      path: { type: 'string', description: '文件路径（必须在工作区内）' },
      offset: { type: 'number', description: '起始行号（从 1 开始，默认 1）' },
      limit: { type: 'number', description: `最多读取行数（默认 ${DEFAULT_READ_LIMIT}，最大 ${MAX_READ_LIMIT}）` },
    },
    required: ['path'],
    additionalProperties: false,
  },
  isConcurrencySafe: true,
  isReadOnly: true,
  maxResultChars: 30_000,
  execute: async (
    { path, offset = 1, limit = DEFAULT_READ_LIMIT }: { path: string; offset?: number; limit?: number },
    ctx?: ToolExecutionContext,
  ) => {
    try {
      const { resolvedPath, relativePath } = await resolveWorkspacePath(path, {
        workspaceRoot: getWorkspaceRoot(ctx),
        mustExist: true,
      });

      const stat = await fs.stat(resolvedPath);
      if (stat.isDirectory()) {
        return `[错误] "${path}" 是目录，请使用 list_directory 查看`;
      }

      const content = await fs.readFile(resolvedPath, 'utf-8');
      const lines = content.split('\n');
      const totalLines = lines.length;

      const startLine = Math.max(1, Math.floor(offset));
      const clampedLimit = Math.min(MAX_READ_LIMIT, Math.max(1, Math.floor(limit)));

      if (startLine > totalLines) {
        return `[${relativePath}] 共 ${totalLines} 行，请求的起始行 ${startLine} 超出文件范围`;
      }

      const endLine = Math.min(totalLines, startLine + clampedLimit - 1);
      const slice = lines.slice(startLine - 1, endLine);
      const width = String(endLine).length;
      const numbered = slice
        .map((line, idx) => `${String(startLine + idx).padStart(width, ' ')} | ${line}`)
        .join('\n');

      const footer =
        endLine < totalLines
          ? `\n\n[显示 ${relativePath} 第 ${startLine}-${endLine} 行 / 共 ${totalLines} 行；可传 offset=${endLine + 1} 继续读取]`
          : `\n\n[显示 ${relativePath} 第 ${startLine}-${endLine} 行 / 共 ${totalLines} 行（已到文件末尾）]`;

      return numbered + footer;
    } catch (err) {
      return `[读取失败] ${err instanceof Error ? err.message : String(err)}`;
    }
  },
};

export const writeFileTool: ToolDefinition = {
  name: 'write_file',
  description: '写入内容到工作区内的指定文件（自动创建父目录）',
  parameters: {
    type: 'object',
    properties: {
      path: { type: 'string', description: '文件路径（必须在工作区内）' },
      content: { type: 'string', description: '要写入的内容' },
    },
    required: ['path', 'content'],
    additionalProperties: false,
  },
  isConcurrencySafe: false,
  isReadOnly: false,
  execute: async (
    { path, content }: { path: string; content: string },
    ctx?: ToolExecutionContext,
  ) => {
    try {
      const { resolvedPath, relativePath } = await resolveWorkspacePath(path, {
        workspaceRoot: getWorkspaceRoot(ctx),
      });
      await fs.mkdir(dirname(resolvedPath), { recursive: true });
      await fs.writeFile(resolvedPath, content, 'utf-8');
      return `已写入 ${content.length} 字符到 ${relativePath}`;
    } catch (err) {
      return `[写入失败] ${err instanceof Error ? err.message : String(err)}`;
    }
  },
};

export const editFileTool: ToolDefinition = {
  name: 'edit_file',
  description: '精确替换工作区内文件中的指定内容。用 old_string 定位要替换的文本，用 new_string 替换它。不是全量覆写——只改你指定的部分',
  parameters: {
    type: 'object',
    properties: {
      path: { type: 'string', description: '文件路径（必须在工作区内）' },
      old_string: { type: 'string', description: '要被替换的原始文本（必须精确匹配）' },
      new_string: { type: 'string', description: '替换后的新文本' },
    },
    required: ['path', 'old_string', 'new_string'],
    additionalProperties: false,
  },
  isConcurrencySafe: false,
  isReadOnly: false,
  execute: async (
    { path, old_string, new_string }: { path: string; old_string: string; new_string: string },
    ctx?: ToolExecutionContext,
  ) => {
    try {
      const { resolvedPath, relativePath } = await resolveWorkspacePath(path, {
        workspaceRoot: getWorkspaceRoot(ctx),
        mustExist: true,
      });

      const content = await fs.readFile(resolvedPath, 'utf-8');
      const count = content.split(old_string).length - 1;

      if (count === 0) {
        return `未找到匹配内容。请检查 old_string 是否与文件中的文本完全一致（包括空格和换行）`;
      }
      if (count > 1) {
        return `找到 ${count} 处匹配，请提供更多上下文让 old_string 唯一`;
      }

      const updated = content.replace(old_string, new_string);
      await fs.writeFile(resolvedPath, updated, 'utf-8');
      return `已替换 ${relativePath} 中的内容（${old_string.length} → ${new_string.length} 字符）`;
    } catch (err) {
      return `[编辑失败] ${err instanceof Error ? err.message : String(err)}`;
    }
  },
};

export const globTool: ToolDefinition = {
  name: 'glob',
  description: '按模式在工作区内搜索文件。支持 * 和 ** 通配符，如 "src/**/*.ts" 匹配 src 下所有 TypeScript 文件',
  parameters: {
    type: 'object',
    properties: {
      pattern: { type: 'string', description: '搜索模式，如 "**/*.ts"、"src/*.json"' },
      path: { type: 'string', description: '搜索起始目录（工作区内），默认当前目录' },
    },
    required: ['pattern'],
    additionalProperties: false,
  },
  isConcurrencySafe: true,
  isReadOnly: true,
  execute: async (
    { pattern, path = '.' }: { pattern: string; path?: string },
    ctx?: ToolExecutionContext,
  ) => {
    try {
      if (pattern.includes('..')) {
        return `[搜索失败] 模式不允许包含 ".." 路径穿越`;
      }
      const { resolvedPath } = await resolveWorkspacePath(path, {
        workspaceRoot: getWorkspaceRoot(ctx),
        mustExist: true,
      });
      const results = await fg(pattern, {
        cwd: resolvedPath,
        ignore: ['node_modules/**', '.git/**', 'dist/**', '.tmp/**'],
        dot: false,
        onlyFiles: true,
        followSymbolicLinks: false,
      });
      const safeResults = results.filter(rel => !isSensitivePath(rel));
      if (safeResults.length === 0) return `没有找到匹配 "${pattern}" 的文件`;
      return safeResults.sort().join('\n');
    } catch (err) {
      return `[搜索失败] ${err instanceof Error ? err.message : String(err)}`;
    }
  },
};

export const grepTool: ToolDefinition = {
  name: 'grep',
  description: '在工作区文件中异步搜索匹配指定模式的内容。返回匹配的行号和内容',
  parameters: {
    type: 'object',
    properties: {
      pattern: { type: 'string', description: '搜索模式（正则表达式）' },
      path: { type: 'string', description: '搜索路径（工作区内的文件或目录），默认当前目录' },
    },
    required: ['pattern'],
    additionalProperties: false,
  },
  isConcurrencySafe: true,
  isReadOnly: true,
  maxResultChars: 8_000,
  execute: async (
    { pattern, path = '.' }: { pattern: string; path?: string },
    ctx?: ToolExecutionContext,
  ) => {
    let regex: RegExp;
    try {
      regex = new RegExp(pattern, 'i');
    } catch (err) {
      return `[搜索失败] 无效正则表达式: ${err instanceof Error ? err.message : String(err)}`;
    }

    try {
      const { resolvedPath: baseDir, workspaceRoot } = await resolveWorkspacePath(path, {
        workspaceRoot: getWorkspaceRoot(ctx),
        mustExist: true,
      });

      const matches: string[] = [];

      const searchFile = async (filePath: string) => {
        if (matches.length >= MAX_GREP_MATCHES || ctx?.signal?.aborted) return;
        const relFromRoot = relative(workspaceRoot, filePath);
        if (isSensitivePath(relFromRoot)) return;
        if (BINARY_EXTS.has(extname(filePath).toLowerCase())) return;

        let content: string;
        try {
          content = await fs.readFile(filePath, 'utf-8');
        } catch {
          return;
        }

        const lines = content.split('\n');
        const rel = relative(baseDir, filePath) || relFromRoot;
        for (let i = 0; i < lines.length; i++) {
          if (regex.test(lines[i])) {
            matches.push(`${rel}:${i + 1}: ${lines[i].trimEnd()}`);
            if (matches.length >= MAX_GREP_MATCHES) return;
          }
        }
      };

      const walk = async (dir: string) => {
        if (matches.length >= MAX_GREP_MATCHES || ctx?.signal?.aborted) return;
        let entries;
        try {
          entries = await fs.readdir(dir, { withFileTypes: true });
        } catch {
          return;
        }

        for (const entry of entries) {
          if (matches.length >= MAX_GREP_MATCHES || ctx?.signal?.aborted) return;
          if (SKIP_DIRS.has(entry.name)) continue;
          if (entry.isSymbolicLink()) continue; // 不跟随软链接，防止逃逸工作区
          const full = join(dir, entry.name);
          if (entry.isDirectory()) {
            await walk(full);
          } else if (entry.isFile()) {
            await searchFile(full);
          }
        }
      };

      const stat = await fs.stat(baseDir);
      if (stat.isFile()) {
        await searchFile(baseDir);
      } else {
        await walk(baseDir);
      }

      if (matches.length === 0) return `没有找到匹配 "${pattern}" 的内容`;
      const suffix = matches.length >= MAX_GREP_MATCHES ? `\n... (结果已截断，共 ${MAX_GREP_MATCHES}+ 条匹配)` : '';
      return matches.join('\n') + suffix;
    } catch (err) {
      return `[搜索失败] ${err instanceof Error ? err.message : String(err)}`;
    }
  },
};

export const listDirectoryTool: ToolDefinition = {
  name: 'list_directory',
  description: '列出工作区内指定目录下的文件和子目录',
  parameters: {
    type: 'object',
    properties: {
      path: { type: 'string', description: '目录路径（工作区内），默认为当前目录' },
    },
    required: [],
    additionalProperties: false,
  },
  isConcurrencySafe: true,
  isReadOnly: true,
  execute: async (
    { path = '.' }: { path?: string },
    ctx?: ToolExecutionContext,
  ) => {
    try {
      const { resolvedPath } = await resolveWorkspacePath(path, {
        workspaceRoot: getWorkspaceRoot(ctx),
        mustExist: true,
      });
      const entries = await fs.readdir(resolvedPath, { withFileTypes: true });
      const lines = entries
        .filter(entry => !isSensitivePath(entry.name))
        .sort((a, b) => a.name.localeCompare(b.name))
        .map(entry => {
          const tag = entry.isDirectory() ? '[DIR]' : entry.isSymbolicLink() ? '[LINK]' : '[FILE]';
          return `${tag} ${entry.name}`;
        });
      return lines.join('\n') || '(空目录)';
    } catch (err) {
      return `[列目录失败] ${err instanceof Error ? err.message : String(err)}`;
    }
  },
};
