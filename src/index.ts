const command = process.argv[2];

if (command === 'init') {
  import('./config/init.js').then(m => m.runInit());
} else if (command === 'server') {
  // 无头服务模式：适用于 Docker / Kubernetes 生产部署，仅启动 HTTP/SSE、Channel 与 Cron
  import('./main.js').then(m => m.startAgent({ headless: true }).catch(console.error));
} else {
  import('./main.js').then(m => m.startAgent().catch(console.error));
}
