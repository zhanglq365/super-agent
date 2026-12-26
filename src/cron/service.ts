import type { CronJobConfig, CronJobState, RunLog, JobPayload } from './types.js';
import { parseSchedule, getNextCronTime } from './parser.js';
import { CronStore } from './store.js';
import { logger } from '../observability/logger.js';

export interface CronExecutor {
  runAgentPrompt: (prompt: string, timeout?: number) => Promise<string>;
  notify?: (message: string) => void;
}

export type CronHandlerFn = () => string | Promise<string>;

export class CronService {
  private jobs = new Map<string, CronJobState>();
  private handlers = new Map<string, CronHandlerFn>();
  private store: CronStore;
  private executor?: CronExecutor;
  private running = false;

  constructor(baseDir = '.') {
    this.store = new CronStore(baseDir);
    this.store.init();
  }

  registerHandler(name: string, fn: CronHandlerFn): void {
    this.handlers.set(name, fn);
  }

  setExecutor(executor: CronExecutor): void {
    this.executor = executor;
  }

  load(): void {
    const configs = this.store.loadJobs();
    for (const config of configs) {
      if (config.enabled) {
        this.jobs.set(config.id, {
          config, timerId: null, consecutiveFailures: 0, running: false,
        });
      }
    }
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    for (const state of this.jobs.values()) {
      if (state.config.enabled) this.scheduleJob(state);
    }
  }

  stop(): void {
    this.running = false;
    for (const state of this.jobs.values()) {
      if (state.timerId) { clearTimeout(state.timerId); state.timerId = null; }
    }
  }

  add(config: CronJobConfig): void {
    if (this.jobs.has(config.id)) throw new Error(`任务 ${config.id} 已存在`);
    const state: CronJobState = { config, timerId: null, consecutiveFailures: 0, running: false };
    this.jobs.set(config.id, state);
    this.persist();
    if (this.running && config.enabled) this.scheduleJob(state);
  }

  remove(id: string): boolean {
    const state = this.jobs.get(id);
    if (!state) return false;
    if (state.timerId) clearTimeout(state.timerId);
    this.jobs.delete(id);
    this.persist();
    return true;
  }

  enable(id: string): boolean {
    const state = this.jobs.get(id);
    if (!state) return false;
    state.config.enabled = true;
    state.consecutiveFailures = 0;
    this.persist();
    if (this.running) this.scheduleJob(state);
    return true;
  }

  disable(id: string): boolean {
    const state = this.jobs.get(id);
    if (!state) return false;
    state.config.enabled = false;
    if (state.timerId) { clearTimeout(state.timerId); state.timerId = null; }
    this.persist();
    return true;
  }

  list(): Array<{ config: CronJobConfig; status: string; lastRun?: RunLog }> {
    return Array.from(this.jobs.values()).map(state => ({
      config: state.config,
      status: state.running ? 'running'
        : !state.config.enabled ? 'disabled'
          : state.timerId ? 'scheduled' : 'idle',
      lastRun: state.lastRun,
    }));
  }

  async runNow(id: string): Promise<string> {
    const state = this.jobs.get(id);
    if (!state) return `任务 ${id} 不存在`;
    return this.executeJob(state);
  }

  getRecentLogs(jobId?: string, limit?: number): RunLog[] {
    return this.store.getRecentLogs(jobId, limit);
  }

  private scheduleJob(state: CronJobState): void {
    if (state.timerId) { clearTimeout(state.timerId); state.timerId = null; }
    try {
      const parsed = parseSchedule(state.config.schedule);
      let delayMs: number;
      switch (parsed.type) {
        case 'interval': delayMs = parsed.intervalMs!; break;
        case 'once': {
          const diff = parsed.onceAt!.getTime() - Date.now();
          if (diff <= 0) { this.executeJob(state); return; }
          delayMs = diff; break;
        }
        case 'cron': delayMs = getNextCronTime(parsed.cronInstance!); break;
      }
      state.timerId = setTimeout(async () => {
        await this.executeJob(state);
        if (parsed.type !== 'once' && state.config.enabled && this.running) {
          this.scheduleJob(state);
        } else if (parsed.type === 'once') { this.remove(state.config.id); }
      }, delayMs);
    } catch (err: any) {
      logger.error('cron.schedule_failed', { jobId: state.config.id, error: err.message });
    }
  }

  private async executeJob(state: CronJobState): Promise<string> {
    if (state.running) return '任务正在执行中';
    state.running = true;
    const startedAt = new Date().toISOString();
    let output = ''; let status: RunLog['status'] = 'success'; let error: string | undefined;
    try {
      const timeout = state.config.timeout || 60000;
      output = await this.runPayload(state.config.payload, timeout);
      state.consecutiveFailures = 0;
    } catch (err: any) {
      status = err.message?.includes('timeout') ? 'timeout' : 'error';
      error = err.message; output = `执行失败: ${err.message}`;
      state.consecutiveFailures++;
      const maxRetries = state.config.maxRetries ?? 3;
      if (state.consecutiveFailures >= maxRetries) {
        state.config.enabled = false;
        logger.warn('cron.job_auto_disabled', {
          jobId: state.config.id,
          consecutiveFailures: state.consecutiveFailures,
          maxRetries,
        });
        this.persist();
      }
    } finally { state.running = false; }

    const log: RunLog = { jobId: state.config.id, startedAt, finishedAt: new Date().toISOString(), status, output: output.slice(0, 1000), error };
    state.lastRun = log;
    this.store.appendLog(log);
    if (this.executor?.notify) {
      const icon = status === 'success' ? '✓' : '✗';
      this.executor.notify(`[cron] ${icon} ${state.config.name}: ${output.slice(0, 200)}`);
    }
    return output;
  }

  private async runPayload(payload: JobPayload, timeout: number): Promise<string> {
    if (!this.executor) return '[cron] 未设置执行器，无法运行任务';
    if (payload.type === 'agent') {
      return this.executor.runAgentPrompt(payload.prompt, timeout);
    }
    if (payload.type === 'handler') {
      const fn = this.handlers.get(payload.handler);
      if (fn) {
        return fn();
      }
      return `[handler] 未注册的 handler: ${payload.handler}`;
    }
    return '未知 payload 类型';
  }

  private persist(): void {
    const configs = Array.from(this.jobs.values())
      .filter(s => s.config.source === 'runtime').map(s => s.config);
    const existing = this.store.loadJobs().filter(j => j.source === 'config');
    this.store.saveJobs([...existing, ...configs]);
  }
}