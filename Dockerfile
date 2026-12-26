# ── Stage 1: 构建阶段（含原生扩展 better-sqlite3 / sqlite-vec 编译工具链） ──
FROM node:22-bookworm-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 make g++ \
    && rm -rf /var/lib/apt/lists/*

RUN corepack enable

COPY package.json pnpm-lock.yaml* tsconfig.json ./
RUN pnpm install --frozen-lockfile || pnpm install

COPY src ./src
RUN pnpm build

# 裁剪为仅含生产依赖的 node_modules（保留已编译的原生 .node 二进制）
RUN pnpm prune --prod

# ── Stage 2: 轻量生产运行镜像（非 root 用户运行） ─────────────────────────
FROM node:22-bookworm-slim AS runner

WORKDIR /app

ENV NODE_ENV=production \
    HOST=0.0.0.0 \
    PORT=3001 \
    LOG_FORMAT=json

COPY --from=builder --chown=node:node /app/package.json ./
COPY --from=builder --chown=node:node /app/node_modules ./node_modules
COPY --from=builder --chown=node:node /app/dist ./dist
COPY --chown=node:node .skills ./.skills
COPY --chown=node:node app ./app

# 预创建有状态持久化目录（含 SQLite WAL 专用 .data 目录）并赋予 node 用户写权限
RUN mkdir -p /app/.data /app/.sessions /app/.memory /app/.usage /app/.traces /app/.cron /app/docs \
    && chown -R node:node /app

USER node

EXPOSE 3001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:' + (process.env.PORT || 3001) + '/healthz').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["node", "dist/index.js", "server"]
