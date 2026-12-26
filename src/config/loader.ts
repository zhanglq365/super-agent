import fs from 'node:fs';
import { SuperAgentConfigSchema, type SuperAgentConfig } from './schema.js';

export const CONFIG_FILE = 'super-agent.config.json';

export type ConfigErrorCode = 'PARSE_ERROR' | 'VALIDATION_ERROR';

export interface ConfigValidationIssue {
  path: string;
  message: string;
}

/**
 * 配置加载与校验异常：
 * 替代原先库函数内部的 process.exit(1)，让测试、AgentRuntime 与服务入口均可安全捕获处理。
 */
export class ConfigError extends Error {
  readonly code: ConfigErrorCode;
  readonly configPath: string;
  readonly issues: ConfigValidationIssue[];

  constructor(
    code: ConfigErrorCode,
    configPath: string,
    message: string,
    issues: ConfigValidationIssue[] = [],
  ) {
    super(message);
    this.name = 'ConfigError';
    this.code = code;
    this.configPath = configPath;
    this.issues = issues;
  }
}

const ENV_VAR_RE = /\$\{([A-Z_][A-Z0-9_]*)\}/g;

function substituteEnvVars(obj: unknown): unknown {
  if (typeof obj === 'string') {
    return obj.replace(ENV_VAR_RE, (match, name) => {
      const val = process.env[name];
      if (val === undefined) {
        console.warn(`  ⚠ 环境变量 ${name} 未设置，保留原值`);
        return match;
      }
      return val;
    });
  }
  if (Array.isArray(obj)) return obj.map(substituteEnvVars);
  if (obj !== null && typeof obj === 'object') {
    const result: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(obj as Record<string, unknown>)) {
      result[key] = substituteEnvVars(value);
    }
    return result;
  }
  return obj;
}

export function loadConfig(path = CONFIG_FILE): SuperAgentConfig {
  if (!fs.existsSync(path)) {
    console.log(`  未找到 ${path}，使用默认配置`);
    console.log('  运行 pnpm run init 生成配置文件\n');
    return SuperAgentConfigSchema.parse({});
  }

  let raw: unknown;
  try {
    raw = JSON.parse(fs.readFileSync(path, 'utf-8'));
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new ConfigError('PARSE_ERROR', path, `解析 ${path} 失败: ${detail}`);
  }

  const substituted = substituteEnvVars(raw);

  const result = SuperAgentConfigSchema.safeParse(substituted);
  if (!result.success) {
    const issues: ConfigValidationIssue[] = result.error.issues.map(issue => ({
      path: issue.path.join('.'),
      message: issue.message,
    }));
    const summary = issues.map(i => `${i.path || '(root)'}: ${i.message}`).join('; ');
    throw new ConfigError(
      'VALIDATION_ERROR',
      path,
      `配置文件 ${path} 校验失败: ${summary}`,
      issues,
    );
  }

  console.log(`  ✓ 已加载 ${path}`);
  return result.data;
}
