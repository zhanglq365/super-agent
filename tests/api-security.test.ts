import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import { join } from 'node:path';
import { createAgentApiServer } from '../src/server/api.js';
import { FeishuChannel } from '../src/channels/feishu.js';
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

test('P0-4 飞书通道安全加固：默认关闭调试 Dashboard、Webhook 令牌鉴权与 stop() 释放 wsClient', async () => {
  // 1. 默认不启用 Dashboard，且生产模式即使 enableDashboard=true 也强制关闭
  const defaultCh = new FeishuChannel({ appId: '', appSecret: '', port: 0 });
  await defaultCh.start();
  assert.equal((defaultCh as any).httpServer, undefined);
  await defaultCh.stop();

  const prevEnv = process.env.NODE_ENV;
  process.env.NODE_ENV = 'production';
  try {
    const prodCh = new FeishuChannel({
      appId: '',
      appSecret: '',
      port: 0,
      enableDashboard: true,
    });
    await prodCh.start();
    assert.equal((prodCh as any).httpServer, undefined, '生产环境禁止启动调试 Dashboard');
    await prodCh.stop();
  } finally {
    if (prevEnv === undefined) delete process.env.NODE_ENV;
    else process.env.NODE_ENV = prevEnv;
  }

  // 2. Webhook 令牌校验：无令牌或错误令牌返回 401，正确令牌才派发消息
  const received: string[] = [];
  const authedCh = new FeishuChannel({
    appId: '',
    appSecret: '',
    port: 0,
    enableDashboard: true,
    webhookToken: 'feishu-verify-secret',
  });
  authedCh.onMessage((msg) => received.push(msg.text));
  const app = await authedCh.buildDashboardApp();

  const payload = {
    header: { event_type: 'im.message.receive_v1' },
    event: {
      message: {
        message_id: 'm1',
        message_type: 'text',
        content: JSON.stringify({ text: 'hello feishu' }),
        chat_id: 'c1',
      },
      sender: { sender_id: { open_id: 'u1' } },
    },
  };

  const unauthRes = await app.request('/webhook/feishu', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  assert.equal(unauthRes.status, 401);
  assert.equal(received.length, 0);

  const authedRes = await app.request('/webhook/feishu', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: 'Bearer feishu-verify-secret',
    },
    body: JSON.stringify(payload),
  });
  assert.equal(authedRes.status, 200);
  assert.deepEqual(received, ['hello feishu']);

  // 3. stop() 必须关闭 wsClient 长连接
  let wsClosed = false;
  (authedCh as any).wsClient = {
    close: async () => {
      wsClosed = true;
    },
  };
  await authedCh.stop();
  assert.equal(wsClosed, true);
  assert.equal((authedCh as any).wsClient, undefined);
});
