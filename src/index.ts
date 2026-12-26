import { ConfigError } from './config/loader.js';

function handleStartupError(err: unknown): never {
  if (err instanceof ConfigError) {
    console.error(`  ✗ ${err.message}`);
    for (const issue of err.issues) {
      console.error(`    - ${issue.path || '(root)'}: ${issue.message}`);
    }
  } else {
    console.error(err);
  }
  process.exit(1);
}

const command = process.argv[2];

if (command === 'init') {
  import('./config/init.js').then(m => m.runInit()).catch(handleStartupError);
} else if (command === 'server') {
  // 无头服务模式：适用于 Docker / Kubernetes 生产部署，仅启动 HTTP/SSE、Channel 与 Cron
  import('./main.js').then(m => m.startAgent({ headless: true })).catch(handleStartupError);
} else {
  import('./main.js').then(m => m.startAgent()).catch(handleStartupError);
}
