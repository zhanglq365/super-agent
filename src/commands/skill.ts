import { type ModelMessage } from 'ai';
import { agentLoop } from '../agent/loop.js';
import { createCliLoopRenderer } from '../agent/cli-renderer.js';
import type { CommandHandler } from './index.js';
import type { SkillLoader } from '../skills/loader.js';

export function createSkillCommands(skillLoader: SkillLoader, activeSkills: Set<string>): CommandHandler[] {
  return [
    // /skill list
    (cmd) => {
      if (cmd !== '/skill' && cmd !== '/skill list' && cmd !== 'skill list') return false;
      const skills = skillLoader.list();
      if (skills.length === 0) {
        console.log('\n[skills] 没有找到任何 skill。在 .skills/ 目录下创建 skill-name/SKILL.md 即可。\n');
        return true;
      }
      console.log(`\n[skills] 共 ${skills.length} 个可用：`);
      for (const s of skills) {
        const active = activeSkills.has(s.name) ? ' ✓ 已激活' : '';
        console.log(`  /${s.name} — ${s.description}${active}`);
      }
      console.log('');
      return true;
    },

    // /skill load <name> — 通过消息流注入 <system-reminder>，保持 System Prompt 静态不变
    (cmd, ctx) => {
      const match = cmd.match(/^\/skill\s+load\s+(\S+)$/);
      if (!match) return false;
      const name = match[1];
      const skill = skillLoader.get(name);
      if (!skill) {
        console.log(`\n[skills] 找不到 skill: ${name}\n`);
        return true;
      }
      // 仅在首次激活时把 Skill 正文以 <system-reminder> 追加到消息流尾部，避免改写静态 System Prompt 击穿 KV Cache
      if (!activeSkills.has(name)) {
        activeSkills.add(name);
        const reminder = skillLoader.formatActivationReminder(name);
        if (reminder) {
          const reminderMsg: ModelMessage = { role: 'user', content: reminder };
          ctx.messages.push(reminderMsg);
          ctx.timestamps.set(ctx.messages.length - 1, Date.now());
          ctx.sessionStore.append(reminderMsg);
        }
      }
      console.log(`\n[skills] 已激活: ${name} — ${skill.description}\n`);
      return true;
    },

    // /skill unload <name>
    (cmd) => {
      const match = cmd.match(/^\/skill\s+unload\s+(\S+)$/);
      if (!match) return false;
      const name = match[1];
      if (!activeSkills.has(name)) {
        console.log(`\n[skills] ${name} 未激活\n`);
        return true;
      }
      activeSkills.delete(name);
      console.log(`\n[skills] 已卸载: ${name}\n`);
      return true;
    },

    // /<skill-name> — 直接用 /code-review 激活并触发（不污染静态 System Prompt）
    (cmd, ctx) => {
      if (!cmd.startsWith('/')) return false;
      const parts = cmd.slice(1).split(/\s+/);
      const name = parts[0];
      const skill = skillLoader.get(name);
      if (!skill) return false;

      const newlyActivated = !activeSkills.has(name);
      activeSkills.add(name);
      console.log(`\n[skills] 激活 ${name}，开始执行...`);

      const args = parts.slice(1).join(' ');
      const reminder = newlyActivated ? skillLoader.formatActivationReminder(name) : null;
      const segments = [
        reminder,
        args ? `请按 ${name} 技能规范处理以下任务：${args}` : `请按 ${name} 技能规范开始执行。`,
      ].filter(Boolean);

      const promptText = segments.join('\n\n');
      if (ctx.runTurn) {
        void ctx.runTurn(promptText).finally(() => ctx.ask());
        return 'async';
      }

      const userMsg: ModelMessage = { role: 'user', content: promptText };
      ctx.messages.push(userMsg);
      ctx.timestamps.set(ctx.messages.length - 1, Date.now());
      ctx.sessionStore.append(userMsg);

      const currentSystem = ctx.builder.build(ctx.makePromptCtx());
      const beforeLen = ctx.messages.length;

      agentLoop(ctx.model, ctx.registry, ctx.messages, currentSystem, {
        tracker: ctx.tracker,
        timestamps: ctx.timestamps,
        onEvent: createCliLoopRenderer(),
      }).then(() => {
        const newMessages = ctx.messages.slice(beforeLen);
        const now = Date.now();
        for (let i = beforeLen; i < ctx.messages.length; i++) ctx.timestamps.set(i, now);
        ctx.sessionStore.appendAll(newMessages);
        ctx.ask();
      });

      return 'async';
    },
  ];
}
