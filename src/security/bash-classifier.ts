export type RiskLevel = 'safe' | 'moderate' | 'dangerous';

interface ClassifyResult {
  level: RiskLevel;
  reason?: string;
}

const DANGEROUS_PATTERNS: Array<{ pattern: RegExp; reason: string }> = [
  { pattern: /\brm\s+(-[a-zA-Z]*f[a-zA-Z]*\s+|.*-rf\b|.*--force)/, reason: '强制删除文件' },
  { pattern: /\brm\s+-[a-zA-Z]*r/, reason: '递归删除' },
  { pattern: /\bfind\b.*\s(-delete|-exec\s+rm\b)/, reason: 'find 批量删除文件' },
  { pattern: /\bsudo\b/, reason: '提权操作' },
  { pattern: /\bmkfs\b/, reason: '格式化磁盘' },
  { pattern: /\bdd\s+.*of=\/dev\//, reason: '直接写设备' },
  { pattern: /:\(\)\s*\{.*\|.*&\s*\}/, reason: 'Fork bomb' },
  { pattern: />\s*\/dev\/sd[a-z]/, reason: '覆写磁盘设备' },
  { pattern: /\bchmod\s+777\b/, reason: '开放所有权限' },
  { pattern: /\bcurl\b.*\|\s*(ba)?sh/, reason: '远程脚本执行' },
  { pattern: /\bwget\b.*\|\s*(ba)?sh/, reason: '远程脚本执行' },
  { pattern: /\bbase64\b.*(-d|--decode).*\|\s*(ba)?sh/, reason: '混淆脚本解码执行' },
  { pattern: /\bnc\b.*(-e|-c)\s*(\/bin\/)?(ba)?sh/, reason: '反弹 Shell' },
  { pattern: /\beval\b/, reason: 'eval 动态执行' },
  { pattern: />\s*\/etc\//, reason: '覆写系统配置' },
  { pattern: /\/etc\/(shadow|passwd)\b/, reason: '访问系统账户敏感文件' },
  { pattern: /(?:^|[\s"'/=])\.env(?!\.(example|sample|template)\b)(?:$|\.[a-zA-Z0-9_-]+|[\s"'|;&])/, reason: '访问敏感环境变量文件 .env' },
  { pattern: /(?:^|[\s"'/])(id_rsa|id_ed25519|\.ssh\/)/, reason: '访问 SSH 私钥目录' },
  { pattern: /\bcurl\b.*(\s-d\s*@|\s--data(?:-binary|-raw)?\s*@|\s-F\s+[^=\s]+=@)/, reason: '通过 curl 外传本地文件' },
];

const MODERATE_PATTERNS: Array<{ pattern: RegExp; reason: string }> = [
  { pattern: /\brm\b/, reason: '删除文件' },
  { pattern: /\bmv\b/, reason: '移动/重命名文件' },
  { pattern: /\bchmod\b/, reason: '修改权限' },
  { pattern: /\bchown\b/, reason: '修改所有者' },
  { pattern: /\bkill\b/, reason: '终止进程' },
  { pattern: /\bpkill\b/, reason: '批量终止进程' },
  { pattern: /\bgit\s+push\b/, reason: 'Git 推送' },
  { pattern: /\bgit\s+reset\s+--hard\b/, reason: 'Git 硬重置' },
  { pattern: /\bnpm\s+publish\b/, reason: '发布 npm 包' },
  { pattern: /\bdocker\s+rm\b/, reason: '删除容器' },
  { pattern: /\b(python3?|perl|ruby)\s+-c\b/, reason: '内联脚本解释器执行' },
  { pattern: /\b(node|tsx)\s+(-e|--eval)\b/, reason: '内联 JS/TS 脚本执行' },
  { pattern: /\b(sh|bash|zsh)\s+-c\b/, reason: '子 Shell 动态执行' },
  { pattern: /(?:^|[;&|]\s*)(env|printenv)\b/, reason: '读取环境变量' },
];

export function classifyBashCommand(command: string): ClassifyResult {
  for (const { pattern, reason } of DANGEROUS_PATTERNS) {
    if (pattern.test(command)) {
      return { level: 'dangerous', reason };
    }
  }

  for (const { pattern, reason } of MODERATE_PATTERNS) {
    if (pattern.test(command)) {
      return { level: 'moderate', reason };
    }
  }

  return { level: 'safe' };
}