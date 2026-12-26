import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs/promises';
import { join, relative } from 'node:path';
import type { ToolDefinition, ToolExecutionContext } from './registry.js';
import { resolveWorkspacePath } from '../security/sandbox.js';
import { redactSensitiveOutput } from '../security/guardrails.js';

const DEFAULT_TIMEOUT_MS = 30_000;
const MAX_TIMEOUT_MS = 120_000;
const MAX_CAPTURE_BYTES = 2 * 1024 * 1024; // 内存上限 2MB，防止子进程无限刷屏 OOM
const SPILL_THRESHOLD_CHARS = 24_000;

/** 仅透传子进程运行必需的基础环境变量，隔离宿主机 API Key / Secret */
const SAFE_ENV_KEYS = new Set([
  'PATH',
  'HOME',
  'USER',
  'LOGNAME',
  'SHELL',
  'LANG',
  'LC_ALL',
  'LC_CTYPE',
  'TERM',
  'TZ',
  'TMPDIR',
  'TEMP',
  'TMP',
  'PWD',
  'NODE_ENV',
  'CI',
  'NO_COLOR',
  'FORCE_COLOR',
  'SystemRoot',
  'COMSPEC',
  'PATHEXT',
  'USERPROFILE',
  'APPDATA',
  'LOCALAPPDATA',
]);

export function buildSanitizedEnv(
  baseEnv: NodeJS.ProcessEnv = process.env,
  extraAllowedKeys: string[] = [],
): NodeJS.ProcessEnv {
  const allowed = new Set([...SAFE_ENV_KEYS, ...extraAllowedKeys]);
  const sanitized: NodeJS.ProcessEnv = {};
  for (const key of allowed) {
    const val = baseEnv[key];
    if (val !== undefined) {
      sanitized[key] = val;
    }
  }
  return sanitized;
}

function killProcessGroup(child: ChildProcess): void {
  if (!child.pid || child.killed) return;
  try {
    if (process.platform !== 'win32') {
      // detached: true 启动后 pid 即为进程组 ID，负号可连同子孙进程一并杀死，避免僵尸进程
      process.kill(-child.pid, 'SIGTERM');
      setTimeout(() => {
        try {
          if (child.exitCode === null && child.pid) {
            process.kill(-child.pid, 'SIGKILL');
          }
        } catch { /* process already exited */ }
      }, 1500).unref();
    } else {
      child.kill('SIGTERM');
    }
  } catch {
    try {
      child.kill('SIGKILL');
    } catch { /* ignore */ }
  }
}

async function spillOutputToDisk(
  workspaceRoot: string,
  command: string,
  output: string,
): Promise<string> {
  const spillDir = join(workspaceRoot, '.tmp');
  await fs.mkdir(spillDir, { recursive: true });
  const fileName = `bash-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.log`;
  const filePath = join(spillDir, fileName);
  await fs.writeFile(filePath, `# command: ${command}\n\n${output}`, 'utf-8');

  const relPath = relative(workspaceRoot, filePath);
  const head = output.slice(0, 2500);
  const tail = output.slice(-1500);
  return (
    `${head}\n\n` +
    `... [输出共 ${output.length} 字符，已完整落盘至 ${relPath}，可使用 read_file(offset/limit) 或 grep 按需查阅] ...\n\n` +
    `${tail}`
  );
}

export interface RunBashOptions {
  command: string;
  cwd?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
  workspaceRoot?: string;
  spillThresholdChars?: number;
}

export async function runBashAsync(options: RunBashOptions): Promise<string> {
  const {
    command,
    cwd = '.',
    signal,
    workspaceRoot,
    spillThresholdChars = SPILL_THRESHOLD_CHARS,
  } = options;

  if (signal?.aborted) {
    return '[命令已取消] 执行前收到中断信号';
  }

  let resolvedCwd: string;
  let realRoot: string;
  try {
    const resolved = await resolveWorkspacePath(cwd, {
      workspaceRoot,
      mustExist: true,
    });
    resolvedCwd = resolved.resolvedPath;
    realRoot = resolved.workspaceRoot;
  } catch (err) {
    return `[cwd 校验失败] ${err instanceof Error ? err.message : String(err)}`;
  }

  const timeoutMs = Math.min(
    MAX_TIMEOUT_MS,
    Math.max(100, Math.floor(options.timeoutMs ?? DEFAULT_TIMEOUT_MS)),
  );

  return new Promise<string>((resolvePromise) => {
    let stdout = '';
    let stderr = '';
    let capturedBytes = 0;
    let truncatedByMem = false;
    let timedOut = false;
    let aborted = false;
    let settled = false;

    const child = spawn(command, {
      shell: true,
      cwd: resolvedCwd,
      detached: process.platform !== 'win32',
      stdio: ['ignore', 'pipe', 'pipe'],
      env: buildSanitizedEnv(process.env),
    });

    const onAbort = () => {
      aborted = true;
      killProcessGroup(child);
    };

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    const timer = setTimeout(() => {
      timedOut = true;
      killProcessGroup(child);
    }, timeoutMs);

    const appendChunk = (chunk: Buffer, target: 'stdout' | 'stderr') => {
      if (capturedBytes >= MAX_CAPTURE_BYTES) {
        truncatedByMem = true;
        return;
      }
      const remaining = MAX_CAPTURE_BYTES - capturedBytes;
      const slice = chunk.length > remaining ? chunk.subarray(0, remaining) : chunk;
      capturedBytes += slice.length;
      if (chunk.length > remaining) truncatedByMem = true;
      const text = slice.toString('utf-8');
      if (target === 'stdout') stdout += text;
      else stderr += text;
    };

    child.stdout?.on('data', (chunk: Buffer) => appendChunk(chunk, 'stdout'));
    child.stderr?.on('data', (chunk: Buffer) => appendChunk(chunk, 'stderr'));

    const cleanup = () => {
      clearTimeout(timer);
      if (signal) signal.removeEventListener('abort', onAbort);
    };

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolvePromise(`命令启动失败: ${err.message}`);
    });

    child.on('close', async (code, termSignal) => {
      if (settled) return;
      settled = true;
      cleanup();

      const combined = redactSensitiveOutput(
        [stdout, stderr].filter(Boolean).join(stdout && stderr ? '\n' : ''),
      );
      const memNote = truncatedByMem ? '\n[输出超过 2MB 内存上限，后续内容已丢弃]' : '';

      if (aborted) {
        resolvePromise(`[命令已取消] 收到中断信号${combined ? `\n已捕获输出:\n${combined.slice(0, 1000)}` : ''}`);
        return;
      }

      if (timedOut) {
        resolvePromise(
          `[命令超时] 执行超过 ${timeoutMs}ms 已终止${combined ? `\n已捕获输出:\n${combined.slice(0, 1000)}` : ''}`,
        );
        return;
      }

      const finalOutput = (combined || '(命令执行成功，无输出)') + memNote;

      if (finalOutput.length > spillThresholdChars) {
        try {
          const spilled = await spillOutputToDisk(realRoot, command, finalOutput);
          if (code && code !== 0) {
            resolvePromise(`命令执行失败 (exit ${code}):\n${spilled}`);
          } else {
            resolvePromise(spilled);
          }
          return;
        } catch {
          // 落盘失败时退化为常规截断
        }
      }

      if (code !== 0) {
        const statusDesc = code !== null ? `exit ${code}` : `signal ${termSignal}`;
        resolvePromise(`命令执行失败 (${statusDesc}):\n${finalOutput}`);
        return;
      }

      resolvePromise(finalOutput);
    });
  });
}

export const bashTool: ToolDefinition = {
  name: 'bash',
  description: '异步执行 shell 命令并返回输出（不阻塞主线程，支持工作目录限定、超时控制与超大输出自动落盘）',
  parameters: {
    type: 'object',
    properties: {
      command: { type: 'string', description: '要执行的 shell 命令' },
      cwd: { type: 'string', description: '工作目录（必须在工作区内，默认工作区根目录）' },
      timeout_ms: { type: 'number', description: `超时毫秒数（默认 ${DEFAULT_TIMEOUT_MS}，最大 ${MAX_TIMEOUT_MS}）` },
    },
    required: ['command'],
    additionalProperties: false,
  },
  isConcurrencySafe: false,
  isReadOnly: false,
  maxResultChars: 8_000,
  execute: async (
    { command, cwd, timeout_ms }: { command: string; cwd?: string; timeout_ms?: number },
    ctx?: ToolExecutionContext,
  ) => {
    return runBashAsync({
      command,
      cwd,
      timeoutMs: timeout_ms,
      signal: ctx?.signal,
      workspaceRoot: ctx?.workspaceRoot,
    });
  },
};
