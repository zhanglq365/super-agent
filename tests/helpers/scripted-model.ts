import { MockLanguageModelV3, simulateReadableStream } from 'ai/test';

export interface ScriptedUsage {
  noCacheInputTokens?: number;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
  outputTokens?: number;
}

export type ScriptedTurn =
  | {
      type: 'text';
      text: string;
      usage?: ScriptedUsage;
    }
  | {
      type: 'tool-calls';
      calls: Array<{ toolName: string; args: Record<string, unknown>; toolCallId?: string }>;
      text?: string;
      usage?: ScriptedUsage;
    }
  | {
      type: 'error';
      error: Error;
    };

export type ScriptedTurnStep =
  | ScriptedTurn
  | ((options: any, callIndex: number) => ScriptedTurn | Promise<ScriptedTurn>);

function buildV3Usage(u: ScriptedUsage = {}) {
  const noCache = u.noCacheInputTokens ?? 20;
  const cacheRead = u.cacheReadTokens ?? 0;
  const cacheWrite = u.cacheWriteTokens ?? 0;
  const out = u.outputTokens ?? 10;
  return {
    inputTokens: {
      total: noCache + cacheRead + cacheWrite,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: out,
      text: out,
      reasoning: 0,
    },
  };
}

/**
 * 可编程剧本模型（Deterministic Scripted Trajectory Model）：
 * 按预设轮次确定性驱动 Agent 状态机，支持同时拦截每次调用收到的完整 prompt 与 tools，
 * 用于在不消耗真实 Token 的前提下验证多步 Tool Call、异常重试、死循环熔断与上下文协议契约。
 */
export function createScriptedModel(
  steps: ScriptedTurnStep[],
  modelId = 'mock-model',
) {
  let cursor = 0;

  async function nextTurn(options: any): Promise<ScriptedTurn> {
    const idx = cursor++;
    const step = steps[idx];
    if (!step) {
      throw new Error(`ScriptedModel 剧本已耗尽：收到预期外的第 ${idx + 1} 次调用（共定义 ${steps.length} 步）`);
    }
    return typeof step === 'function' ? await step(options, idx) : step;
  }

  return new MockLanguageModelV3({
    provider: 'scripted-test',
    modelId,
    doGenerate: async (options) => {
      const turn = await nextTurn(options);
      if (turn.type === 'error') throw turn.error;

      const usage = buildV3Usage(turn.usage);
      if (turn.type === 'text') {
        return {
          content: [{ type: 'text', text: turn.text }],
          finishReason: { unified: 'stop', raw: undefined },
          usage,
          warnings: [],
        };
      }

      const content: any[] = [];
      if (turn.text) {
        content.push({ type: 'text', text: turn.text });
      }
      turn.calls.forEach((call, i) => {
        content.push({
          type: 'tool-call',
          toolCallId: call.toolCallId ?? `scripted-call-${cursor}-${i + 1}`,
          toolName: call.toolName,
          input: JSON.stringify(call.args),
        });
      });

      return {
        content,
        finishReason: { unified: 'tool-calls', raw: undefined },
        usage,
        warnings: [],
      };
    },
    doStream: async (options) => {
      const turn = await nextTurn(options);
      if (turn.type === 'error') throw turn.error;

      const usage = buildV3Usage(turn.usage);
      const chunks: any[] = [{ type: 'stream-start', warnings: [] }];

      if (turn.type === 'text') {
        chunks.push(
          { type: 'text-start', id: 'text-1' },
          { type: 'text-delta', id: 'text-1', delta: turn.text },
          { type: 'text-end', id: 'text-1' },
          { type: 'finish', finishReason: { unified: 'stop', raw: undefined }, usage },
        );
      } else {
        if (turn.text) {
          chunks.push(
            { type: 'text-start', id: 'text-1' },
            { type: 'text-delta', id: 'text-1', delta: turn.text },
            { type: 'text-end', id: 'text-1' },
          );
        }
        turn.calls.forEach((call, i) => {
          const id = call.toolCallId ?? `scripted-call-${cursor}-${i + 1}`;
          const argsJson = JSON.stringify(call.args);
          chunks.push(
            { type: 'tool-input-start', id, toolName: call.toolName },
            { type: 'tool-input-delta', id, delta: argsJson },
            { type: 'tool-input-end', id },
            { type: 'tool-call', toolCallId: id, toolName: call.toolName, input: argsJson },
          );
        });
        chunks.push({
          type: 'finish',
          finishReason: { unified: 'tool-calls', raw: undefined },
          usage,
        });
      }

      return {
        stream: simulateReadableStream({
          chunks,
          initialDelayInMs: null,
          chunkDelayInMs: null,
        }),
      };
    },
  });
}
