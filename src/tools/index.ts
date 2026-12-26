import type { ToolDefinition, ToolExecutionContext } from './registry.js';
import { evaluateSafeMath, safeFetch } from '../security/sandbox.js';
import {
  readFileTool,
  writeFileTool,
  editFileTool,
  globTool,
  grepTool,
  listDirectoryTool,
} from './file-tools.js';
import { bashTool } from './shell-tools.js';
import { pickSearchTool, webFetchTool } from './search-tool.js';

export {
  readFileTool,
  writeFileTool,
  editFileTool,
  globTool,
  grepTool,
  listDirectoryTool,
  bashTool,
};

export const calculatorTool: ToolDefinition = {
  name: 'calculator',
  description: '安全计算数学表达式（支持四则运算、取模、幂运算、括号及常见数学函数如 sqrt/abs/round）',
  parameters: {
    type: 'object',
    properties: {
      expression: { type: 'string', description: '数学表达式, 例如: (2 + 3) * 4 或 sqrt(16)' },
    },
    required: ['expression'],
    additionalProperties: false,
  },
  isConcurrencySafe: true,
  isReadOnly: true,
  execute: async ({ expression }: { expression: string }) => {
    try {
      const result = evaluateSafeMath(expression);
      return `${expression} = ${result}`;
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      return `无法计算 "${expression}": ${msg}`;
    }
  },
};

export const fetchUrlTool: ToolDefinition = {
  name: 'fetch_url',
  description: '抓取指定公网 URL 的网页内容并转换为纯文本（自动剥离 HTML 标签，内置 SSRF 防护）',
  parameters: {
    type: 'object',
    properties: {
      url: { type: 'string', description: '完整 URL，必须以 http:// 或 https:// 开头' },
    },
    required: ['url'],
    additionalProperties: false,
  },
  isConcurrencySafe: true,
  isReadOnly: true,
  maxResultChars: 4000,
  execute: async ({ url }: { url: string }, ctx?: ToolExecutionContext) => {
    try {
      const res = await safeFetch(url, {
        headers: { 'User-Agent': 'Mozilla/5.0 SuperAgent' },
        timeoutMs: 10000,
        signal: ctx?.signal,
      });
      if (!res.ok) return `请求失败：HTTP ${res.status}`;
      const html = await res.text();
      return html
        .replace(/<script[\s\S]*?<\/script>/gi, '')
        .replace(/<style[\s\S]*?<\/style>/gi, '')
        .replace(/<[^>]+>/g, ' ')
        .replace(/\s+/g, ' ')
        .trim() || '页面无文本内容';
    } catch (err: any) {
      return `抓取失败：${err.message}`;
    }
  },
};

export const allTools: ToolDefinition[] = [
  calculatorTool,
  readFileTool,
  writeFileTool,
  editFileTool,
  globTool,
  grepTool,
  listDirectoryTool,
  bashTool,
  fetchUrlTool,
  pickSearchTool(),
  webFetchTool,
];
