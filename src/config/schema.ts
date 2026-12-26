import { z } from 'zod';

export const ModelConfigSchema = z.object({
  provider: z.enum(['dashscope', 'openai', 'custom']).default('dashscope'),
  name: z.string().default('qwen-plus-latest'),
  /** 主模型连续失败/超时或触发 FinOps 软配额时自动降级的备用模型名 */
  fallbackName: z.string().default(''),
  /** 专用于 ContextGuard 摘要压缩的低成本模型名（留空则复用主模型） */
  summaryName: z.string().default(''),
  baseURL: z.string().default('https://dashscope.aliyuncs.com/compatible-mode/v1'),
  apiKey: z.string().default(''),
});

export const PluginConfigSchema = z.object({
  name: z.string(),
  enabled: z.boolean().default(true),
  config: z.record(z.string(), z.string()).default({}),
});

export const FeishuChannelConfigSchema = z.object({
  enabled: z.boolean().default(false),
  appId: z.string().default(''),
  appSecret: z.string().default(''),
  port: z.number().default(3000),
  /** 是否启用本地调试 Dashboard（默认 false，生产环境始终禁止） */
  enableDashboard: z.boolean().default(false),
  /** 可选 Webhook 校验令牌（启用 Dashboard 调试 Webhook 时用于鉴权） */
  webhookToken: z.string().default(''),
});

export const ChannelConfigSchema = z.object({
  feishu: FeishuChannelConfigSchema.prefault({}),
});

export const AgentConfigSchema = z.object({
  maxSpawnDepth: z.number().min(0).max(5).default(1),
  maxConcurrent: z.number().min(1).max(10).default(3),
  defaultTimeout: z.number().default(60000),
});

export const RoleSchema = z.preprocess(
  (val) => (val === 'developer' ? 'owner' : val),
  z.enum(['owner', 'collaborator', 'guest']).default('owner'),
);

export const McpServerConfigSchema = z.object({
  name: z.string(),
  enabled: z.boolean().default(true),
  transport: z.enum(['stdio', 'http', 'mock']).default('stdio'),
  command: z.string().optional(),
  args: z.array(z.string()).default([]),
  env: z.record(z.string(), z.string()).default({}),
  url: z.string().optional(),
  headers: z.record(z.string(), z.string()).default({}),
  timeoutMs: z.number().min(1000).max(120000).default(15000),
});

export const SecurityConfigSchema = z.object({
  defaultRole: RoleSchema,
  workspaceRoot: z.string().default('.'),
  requireApproval: z.boolean().default(true),
  approvalTimeoutMs: z.number().min(1000).max(300000).default(60000),
  auditLog: z.boolean().default(true),
  bashTimestamp: z.boolean().default(true),
});

export const MemoryConfigSchema = z.object({
  dataDir: z.string().default('.'),
});

export const RagConfigSchema = z.object({
  enabled: z.boolean().default(true),
  docsDir: z.string().default('docs'),
  /** SQLite 向量知识库文件路径（默认放在可挂载持久化的 .data/ 目录） */
  dbPath: z.string().default('.data/knowledge.db'),
  embeddingDims: z.number().min(32).max(4096).default(128),
  batchSize: z.number().min(1).max(64).default(10),
});

export const CronConfigSchema = z.object({
  enabled: z.boolean().default(true),
  dataDir: z.string().default('.'),
});

export const SessionConfigSchema = z.object({
  id: z.string().default('default'),
});

export const UsageConfigSchema = z.object({
  trackingFile: z.string().default('.usage/today.jsonl'),
});

export const ServerConfigSchema = z.object({
  enabled: z.boolean().default(false),
  host: z.string().default('127.0.0.1'),
  port: z.number().min(1).max(65535).default(3001),
  apiKey: z.string().default(''),
  /** 允许跨域访问的 Origin 白名单（默认空数组，即禁止任意跨域） */
  corsOrigins: z.array(z.string()).default([]),
  /** 单个 HTTP 请求体最大字节数（默认 256KB） */
  maxBodyBytes: z.number().min(1024).max(10 * 1024 * 1024).default(256 * 1024),
});

export const FinOpsConfigSchema = z.object({
  maxRequestsPerMinute: z.number().min(0).default(30),
  dailyUserBudgetUsd: z.number().min(0).default(5.0),
  dailyGlobalBudgetUsd: z.number().min(0).default(50.0),
  softBudgetRatio: z.number().min(0.1).max(1).default(0.8),
  maxInputChars: z.number().min(256).default(32000),
  redactOutput: z.boolean().default(true),
  drainTimeoutMs: z.number().min(1000).max(120000).default(20000),
});

export const SuperAgentConfigSchema = z.object({
  version: z.string().default('1.0'),
  model: ModelConfigSchema.prefault({}),
  plugins: z.array(PluginConfigSchema).default([]),
  mcpServers: z.array(McpServerConfigSchema).default([]),
  channels: ChannelConfigSchema.prefault({}),
  server: ServerConfigSchema.prefault({}),
  agents: AgentConfigSchema.prefault({}),
  security: SecurityConfigSchema.prefault({}),
  finops: FinOpsConfigSchema.prefault({}),
  memory: MemoryConfigSchema.prefault({}),
  rag: RagConfigSchema.prefault({}),
  cron: CronConfigSchema.prefault({}),
  session: SessionConfigSchema.prefault({}),
  usage: UsageConfigSchema.prefault({}),
});

export type SuperAgentConfig = z.infer<typeof SuperAgentConfigSchema>;
