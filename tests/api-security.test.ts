import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import { join } from 'node:path';
import { createAgentApiServer } from '../src/server/api.js';
import { ToolRegistry } from '../src/tools/registry.js';
import { allTools } from '../src/tools/index.js';
import { createScriptedModel } from './helpers/scripted-model.js';

async function withTempDir(fn: (dir: string) => Promise<void>) {
  const dir = await fs.mkdtemp(join(os.tmpdir(), 'super-agent-api-sec-'));
  try {
    await fn(dir);
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
}

test('P0-1 鉴权 Fail-Closed：requireAuth/生产模式未配置 apiKey 时拒绝启动', () => {
  const registry = new ToolRegistry();
  const model = createScriptedModel([{ type: 'text', text: 'ok' }]);

  assert.throws(
    () =>
      createAgentApiServer({
        model,
        registry,
        requireAuth: true,
        apiKey: '',
        buildSystem: () => 'test',
      }),
    /SUPER_AGENT_API_KEY/,
  );
});

test('P0-1 防越权与入口加固：拒绝客户端 body.role 提权、拦截超大请求体并校验 CORS 白名单', async () => {
  await withTempDir(async (dir) => {
    const registry = new ToolRegistry();
    registry.register(...allTools);
    const model = createScriptedModel([{ type: 'text', text: 'guest ok' }]);

    const runtime = createAgentApiServer({
      model,
      registry,
      apiKey: 'prod-secret-key-123',
      requireAuth: true,
      defaultRole: 'guest',
      corsOrigins: ['https://app.example.com'],
      maxBodyBytes: 1024,
      baseDir: dir,
      traceDir: join(dir, 'traces'),
      buildSystem: () => 'test',
    });

    // 1. 错误 Token 与缺前缀均返回 401
    const wrongToken = await runtime.app.request('/api/v1/sessions/s1/runs', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer wrong-token',
      },
      body: JSON.stringify({ input: 'hi' }),
    });
    assert.equal(wrongToken.status, 401);

    // 2. 客户端尝试通过 body.role="owner" 提权，必须直接被 400 拒绝
    const escalate = await runtime.app.request('/api/v1/sessions/s1/runs', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer prod-secret-key-123',
      },
      body: JSON.stringify({ input: 'hi', role: 'owner' }),
    });
    assert.equal(escalate.status, 400);
    const escJson = (await escalate.json()) as any;
    assert.match(escJson.error, /role/i);
    // 确认会话未被提权
    assert.equal(runtime.sessionManager.get('s1'), undefined);

    // 3. 超大请求体超过 maxBodyBytes (1024) 返回 413
    const huge = await runtime.app.request('/api/v1/sessions/s1/runs', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer prod-secret-key-123',
      },
      body: JSON.stringify({ input: 'a'.repeat(2000) }),
    });
    assert.equal(huge.status, 413);

    // 4. CORS 白名单校验：允许的 Origin 返回 CORS 头，非白名单不返回
    const allowedCors = await runtime.app.request('/api/v1/sessions/s1/runs', {
      method: 'OPTIONS',
      headers: {
        Origin: 'https://app.example.com',
        'Access-Control-Request-Method': 'POST',
      },
    });
    assert.equal(
      allowedCors.headers.get('access-control-allow-origin'),
      'https://app.example.com',
    );

    const blockedCors = await runtime.app.request('/api/v1/sessions/s1/runs', {
      method: 'OPTIONS',
      headers: {
        Origin: 'https://evil.example.com',
        'Access-Control-Request-Method': 'POST',
      },
    });
    assert.equal(blockedCors.headers.get('access-control-allow-origin'), null);

    // 5. 合法请求正常工作，且角色始终保持服务端 defaultRole="guest"
    const okRes = await runtime.app.request('/api/v1/sessions/s1/runs', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer prod-secret-key-123',
      },
      body: JSON.stringify({ input: 'hello' }),
    });
    assert.equal(okRes.status, 200);
    await okRes.text();
    assert.equal(runtime.sessionManager.get('s1')?.toolScope.getRole(), 'guest');
  });
});
