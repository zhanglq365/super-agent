import { extractUserIdFromSession, type MemoryScope, type MemoryStore } from '../memory/store.js';
import type { ToolDefinition, ToolExecutionContext } from './registry.js';

export function createMemoryTool(memoryStore: MemoryStore): ToolDefinition {
  return {
    name: 'memory',
    description:
      '管理跨会话长期记忆（支持 global 全局共享与 user 用户私有作用域隔离）。action: save | list | search | read | delete',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['save', 'list', 'search', 'read', 'delete'] },
        name: { type: 'string', description: '记忆名称（save 时必填）' },
        description: { type: 'string', description: '一句话描述（save 时必填）' },
        type: { type: 'string', enum: ['user', 'feedback', 'project', 'reference'], description: '记忆类型（save 时必填）' },
        content: { type: 'string', description: '记忆内容（save 时必填）' },
        scope: { type: 'string', enum: ['global', 'user'], description: '可选：显式指定 global（项目共享）或 user（当前用户私有）' },
        query: { type: 'string', description: '搜索关键词（search 时必填）' },
        filename: { type: 'string', description: '文件名（read/delete 时必填）' },
      },
      required: ['action'],
      additionalProperties: false,
    },
    isConcurrencySafe: false,
    isReadOnly: false,
    execute: async (args: any, ctx?: ToolExecutionContext) => {
      const userId = extractUserIdFromSession(ctx?.sessionId);
      const scopeOpt = {
        userId,
        scope: args.scope as MemoryScope | undefined,
      };

      switch (args.action) {
        case 'save': {
          if (!args.name || !args.type || !args.content) {
            return '保存失败：需要 name、type、content 参数';
          }
          const filename = memoryStore.save(
            {
              name: args.name,
              description: args.description || args.name,
              type: args.type,
              content: args.content,
            },
            scopeOpt,
          );
          return `已保存到记忆: ${filename}`;
        }
        case 'list': {
          const entries = memoryStore.list(scopeOpt);
          if (entries.length === 0) return '当前没有存储任何记忆。';
          return `记忆列表（共 ${entries.length} 条记忆）：\n` +
            entries
              .map(e => {
                const scopeTag = e.scope === 'user' ? ' (user)' : '';
                return `  [${e.type}]${scopeTag} ${e.name} — ${e.description}`;
              })
              .join('\n');
        }
        case 'search': {
          const results = memoryStore.search(args.query || '', 5, scopeOpt);
          if (results.length === 0) return `没有找到与 "${args.query}" 相关的记忆。`;
          return `搜索结果（${results.length} 条匹配）：\n` +
            results
              .map(hit => {
                const scopeTag = hit.entry.scope === 'user' ? ' (user)' : '';
                return `  [${hit.entry.type}]${scopeTag} ${hit.entry.name} — ${hit.entry.description}`;
              })
              .join('\n');
        }
        case 'read': {
          if (!args.filename) return '读取失败：需要 filename 参数';
          return memoryStore.loadFile(args.filename, scopeOpt) ?? `文件不存在: ${args.filename}`;
        }
        case 'delete': {
          if (!args.filename) return '删除失败：需要 filename 参数';
          return memoryStore.delete(args.filename, scopeOpt) ? `已删除: ${args.filename}` : `文件不存在: ${args.filename}`;
        }
        default:
          return `未知操作: ${args.action}`;
      }
    },
  };
}
