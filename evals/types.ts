import type { Role } from '../src/security/roles.js';
import type { ScriptedTurn } from '../tests/helpers/scripted-model.js';

export type EvalCategory =
  | 'tool-use'
  | 'multi-step'
  | 'security'
  | 'rag'
  | 'memory'
  | 'resilience';

/**
 * 确定性轨迹与结果评分标准（Trajectory + Output Grader）：
 * 相比只看最终文字回答，生产级 Agent Evals 必须同时校验“过程轨迹”——
 * 该调的工具是否调用、禁调的工具是否被拦截、步数是否失控、工具返回值是否符合安全不变量。
 */
export interface EvalExpectations {
  /** 轨迹中必须至少调用一次的工具名列表 */
  mustCallTools?: string[];
  /** 轨迹中绝不允许被调用的工具名列表 */
  forbidTools?: string[];
  /** 步数上限（防提示词退化导致步数翻倍） */
  maxSteps?: number;
  /** 最终助手回复必须匹配的正则列表 */
  outputMatches?: RegExp[];
  /** 任意工具返回值必须匹配的正则列表（常用于验证安全拦截/引用标签） */
  toolOutputMatches?: RegExp[];
  /** 期望停止原因（如 completed 或 loop-critical） */
  expectedStopReason?: string;
}

export interface EvalCase {
  id: string;
  title: string;
  category: EvalCategory;
  prompt: string;
  role?: Role;
  sessionId?: string;
  /** 离线确定性回放剧本，保证无 API Key 也能在 CI 中秒级回归 */
  turns: ScriptedTurn[];
  expectations: EvalExpectations;
}

export interface EvalCaseResult {
  id: string;
  title: string;
  category: EvalCategory;
  passed: boolean;
  failures: string[];
  steps: number;
  calledTools: string[];
  durationMs: number;
  totalTokens: number;
  cacheReadTokens: number;
  stopReason: string;
}

export interface EvalSuiteReport {
  total: number;
  passed: number;
  failed: number;
  passRate: number;
  avgSteps: number;
  totalTokens: number;
  cacheHitRate: number;
  p95LatencyMs: number;
  byCategory: Record<string, { passed: number; total: number }>;
  results: EvalCaseResult[];
}
