import fs from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { basename, dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import dns from 'node:dns/promises';
import net from 'node:net';

// ── 1. 零依赖安全算术表达式解析器（替代 new Function） ──────────────────

const MAX_EXPR_LENGTH = 500;
const MAX_EXPR_DEPTH = 64;

const MATH_CONSTANTS: Record<string, number> = {
  PI: Math.PI,
  E: Math.E,
};

const MATH_FUNCTIONS: Record<string, (...args: number[]) => number> = {
  abs: Math.abs,
  ceil: Math.ceil,
  floor: Math.floor,
  round: Math.round,
  sqrt: Math.sqrt,
  min: Math.min,
  max: Math.max,
  pow: Math.pow,
  log: Math.log,
  sin: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
};

type Token =
  | { type: 'number'; value: number }
  | { type: 'ident'; value: string }
  | { type: 'op'; value: '+' | '-' | '*' | '/' | '%' | '^' }
  | { type: 'lparen' }
  | { type: 'rparen' }
  | { type: 'comma' };

function tokenizeMath(expr: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;

  while (i < expr.length) {
    const ch = expr[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }

    if (/[0-9.]/.test(ch)) {
      const start = i;
      let hasDot = false;
      while (i < expr.length && /[0-9.]/.test(expr[i])) {
        if (expr[i] === '.') {
          if (hasDot) throw new Error(`非法数字格式: ${expr.slice(start, i + 1)}`);
          hasDot = true;
        }
        i++;
      }
      if (i < expr.length && (expr[i] === 'e' || expr[i] === 'E')) {
        i++;
        if (i < expr.length && (expr[i] === '+' || expr[i] === '-')) i++;
        const expStart = i;
        while (i < expr.length && /[0-9]/.test(expr[i])) i++;
        if (i === expStart) throw new Error(`非法科学计数法: ${expr.slice(start, i)}`);
      }
      const raw = expr.slice(start, i);
      const num = Number(raw);
      if (!Number.isFinite(num)) throw new Error(`数值超出范围: ${raw}`);
      tokens.push({ type: 'number', value: num });
      continue;
    }

    if (/[a-zA-Z_]/.test(ch)) {
      const start = i;
      while (i < expr.length && /[a-zA-Z0-9_]/.test(expr[i])) i++;
      const ident = expr.slice(start, i);
      if (!(ident in MATH_CONSTANTS) && !(ident in MATH_FUNCTIONS)) {
        throw new Error(`不允许的标识符: ${ident}`);
      }
      tokens.push({ type: 'ident', value: ident });
      continue;
    }

    if (ch === '+' || ch === '-' || ch === '*' || ch === '/' || ch === '%' || ch === '^') {
      if (ch === '*' && expr[i + 1] === '*') {
        tokens.push({ type: 'op', value: '^' });
        i += 2;
      } else {
        tokens.push({ type: 'op', value: ch });
        i++;
      }
      continue;
    }

    if (ch === '(') {
      tokens.push({ type: 'lparen' });
      i++;
      continue;
    }
    if (ch === ')') {
      tokens.push({ type: 'rparen' });
      i++;
      continue;
    }
    if (ch === ',') {
      tokens.push({ type: 'comma' });
      i++;
      continue;
    }

    throw new Error(`不允许的字符: "${ch}"`);
  }

  return tokens;
}

/**
 * 安全的递归下降数学表达式求值器：
 * 仅允许数字、四则/取模/幂运算、括号与白名单数学常量/函数，杜绝任何代码注入。
 */
export function evaluateSafeMath(expression: string): number {
  if (typeof expression !== 'string' || expression.trim().length === 0) {
    throw new Error('表达式不能为空');
  }
  if (expression.length > MAX_EXPR_LENGTH) {
    throw new Error(`表达式过长（上限 ${MAX_EXPR_LENGTH} 字符）`);
  }

  const tokens = tokenizeMath(expression);
  if (tokens.length === 0) throw new Error('表达式不能为空');

  let pos = 0;
  let depth = 0;

  const peek = () => tokens[pos];
  const consume = () => tokens[pos++];

  function enter(): void {
    depth++;
    if (depth > MAX_EXPR_DEPTH) throw new Error('表达式嵌套过深');
  }

  function leave(): void {
    depth--;
  }

  function parseExpression(): number {
    enter();
    try {
      let left = parseTerm();
      while (peek()?.type === 'op' && (peek() as any).value in { '+': 1, '-': 1 }) {
        const op = (consume() as { type: 'op'; value: '+' | '-' }).value;
        const right = parseTerm();
        left = op === '+' ? left + right : left - right;
      }
      return left;
    } finally {
      leave();
    }
  }

  function parseTerm(): number {
    let left = parsePower();
    while (peek()?.type === 'op' && (peek() as any).value in { '*': 1, '/': 1, '%': 1 }) {
      const op = (consume() as { type: 'op'; value: '*' | '/' | '%' }).value;
      const right = parsePower();
      if ((op === '/' || op === '%') && right === 0) {
        throw new Error('除数不能为 0');
      }
      left = op === '*' ? left * right : op === '/' ? left / right : left % right;
    }
    return left;
  }

  function parsePower(): number {
    const base = parseUnary();
    if (peek()?.type === 'op' && (peek() as any).value === '^') {
      consume();
      const exp = parsePower(); // 右结合
      return Math.pow(base, exp);
    }
    return base;
  }

  function parseUnary(): number {
    const tok = peek();
    if (tok?.type === 'op' && (tok.value === '+' || tok.value === '-')) {
      consume();
      const val = parseUnary();
      return tok.value === '-' ? -val : val;
    }
    return parsePrimary();
  }

  function parsePrimary(): number {
    const tok = peek();
    if (!tok) throw new Error('表达式不完整');

    if (tok.type === 'number') {
      consume();
      return tok.value;
    }

    if (tok.type === 'ident') {
      consume();
      if (peek()?.type === 'lparen') {
        const fn = MATH_FUNCTIONS[tok.value];
        if (!fn) throw new Error(`${tok.value} 不是可调用函数`);
        consume(); // '('
        const args: number[] = [];
        if (peek()?.type !== 'rparen') {
          args.push(parseExpression());
          while (peek()?.type === 'comma') {
            consume();
            args.push(parseExpression());
          }
        }
        if (peek()?.type !== 'rparen') throw new Error(`函数 ${tok.value} 缺少右括号`);
        consume();
        if (args.length === 0) throw new Error(`函数 ${tok.value} 至少需要一个参数`);
        return fn(...args);
      }
      if (tok.value in MATH_CONSTANTS) {
        return MATH_CONSTANTS[tok.value];
      }
      throw new Error(`函数 ${tok.value} 必须使用括号调用`);
    }

    if (tok.type === 'lparen') {
      consume();
      const val = parseExpression();
      if (peek()?.type !== 'rparen') throw new Error('缺少右括号 ")"');
      consume();
      return val;
    }

    throw new Error('表达式语法错误');
  }

  const result = parseExpression();
  if (pos < tokens.length) {
    throw new Error('表达式末尾存在多余内容');
  }
  if (!Number.isFinite(result)) {
    throw new Error('计算结果超出有限数值范围');
  }
  return result;
}

// ── 2. 工作区路径沙箱（防路径穿越 + 防软链接逃逸 + 敏感文件黑名单） ─────

export interface WorkspacePathOptions {
  workspaceRoot?: string;
  /** 是否允许访问敏感文件（如 .env、密钥），默认 false */
  allowSensitive?: boolean;
  /** 是否校验最终目标必须已存在，默认 false */
  mustExist?: boolean;
}

const SENSITIVE_BASENAME_PATTERNS: RegExp[] = [
  /^\.env(\..+)?$/i,
  /^id_rsa(\.pub)?$/i,
  /^id_ed25519(\.pub)?$/i,
  /^id_ecdsa(\.pub)?$/i,
  /\.pem$/i,
  /\.key$/i,
  /\.p12$/i,
  /\.pfx$/i,
  /^\.npmrc$/i,
  /^\.pypirc$/i,
  /^\.netrc$/i,
];

const SENSITIVE_DIR_SEGMENTS = new Set(['.ssh', '.aws', '.gnupg', '.kube']);

export function isSensitivePath(targetPath: string): boolean {
  const normalized = targetPath.replace(/\\/g, '/');
  const segments = normalized.split('/').filter(Boolean);

  for (const seg of segments) {
    if (SENSITIVE_DIR_SEGMENTS.has(seg)) return true;
  }

  const name = basename(targetPath);
  if (/^\.env\.(example|sample|template)$/i.test(name)) {
    return false;
  }
  return SENSITIVE_BASENAME_PATTERNS.some(p => p.test(name));
}

function isWithinRoot(realRoot: string, candidate: string): boolean {
  const rel = relative(realRoot, candidate);
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel));
}

async function resolveNearestRealAncestor(target: string): Promise<{ ancestor: string; tail: string }> {
  let current = target;
  const tailParts: string[] = [];

  while (!existsSync(current)) {
    const parent = dirname(current);
    if (parent === current) break;
    tailParts.unshift(basename(current));
    current = parent;
  }

  const realAncestor = await fs.realpath(current);
  return {
    ancestor: realAncestor,
    tail: tailParts.join(sep),
  };
}

/**
 * 解析并校验路径严格位于 workspaceRoot 内部：
 * 1. 检查词法路径不越界；
 * 2. 通过 fs.realpath 检查目标（或其最近已存在祖先目录）防止软链接逃逸；
 * 3. 默认拦截 .env、私钥与凭证目录。
 */
export async function resolveWorkspacePath(
  targetPath: string,
  options: WorkspacePathOptions = {},
): Promise<{ resolvedPath: string; workspaceRoot: string; relativePath: string }> {
  if (typeof targetPath !== 'string' || targetPath.trim().length === 0) {
    throw new Error('路径不能为空');
  }
  if (targetPath.includes('\0')) {
    throw new Error('非法路径：包含空字节');
  }

  const rawRoot = resolve(options.workspaceRoot || process.cwd());
  const realRoot = await fs.realpath(rawRoot);

  const candidate = resolve(realRoot, targetPath);
  if (!isWithinRoot(realRoot, candidate)) {
    throw new Error(`路径越界：不允许访问工作区外路径 "${targetPath}"`);
  }

  let realTarget: string;
  if (existsSync(candidate)) {
    realTarget = await fs.realpath(candidate);
    if (!isWithinRoot(realRoot, realTarget)) {
      throw new Error(`路径越界：符号链接 "${targetPath}" 指向工作区外位置`);
    }
  } else {
    if (options.mustExist) {
      throw new Error(`文件或目录不存在: ${targetPath}`);
    }
    const { ancestor, tail } = await resolveNearestRealAncestor(candidate);
    if (!isWithinRoot(realRoot, ancestor)) {
      throw new Error(`路径越界：父目录符号链接指向工作区外位置 "${targetPath}"`);
    }
    realTarget = tail ? resolve(ancestor, tail) : ancestor;
  }

  const rel = relative(realRoot, realTarget) || '.';
  if (!options.allowSensitive && isSensitivePath(rel)) {
    throw new Error(`安全拦截：禁止访问敏感文件或凭证路径 "${targetPath}"`);
  }

  return {
    resolvedPath: realTarget,
    workspaceRoot: realRoot,
    relativePath: rel,
  };
}

// ── 3. SSRF 防护（协议校验 + 私网/环回/元数据 IP 拦截 + 安全重定向） ───

export type DnsLookupFn = (hostname: string) => Promise<Array<{ address: string; family: number }>>;

export interface SafeUrlOptions {
  lookupFn?: DnsLookupFn;
  allowHosts?: Set<string>;
}

const BLOCKED_HOSTNAMES = new Set([
  'localhost',
  'localhost.localdomain',
  'metadata.google.internal',
  'metadata',
  'instance-data',
]);

function ipv4ToInt(ip: string): number | null {
  const parts = ip.split('.');
  if (parts.length !== 4) return null;
  let value = 0;
  for (const part of parts) {
    if (!/^\d+$/.test(part)) return null;
    const n = Number(part);
    if (n < 0 || n > 255) return null;
    value = (value << 8) | n;
  }
  return value >>> 0;
}

export function isPrivateOrReservedIP(ip: string): boolean {
  const trimmed = ip.trim().toLowerCase().replace(/^\[|\]$/g, '');
  const zoneIdx = trimmed.indexOf('%');
  const clean = zoneIdx >= 0 ? trimmed.slice(0, zoneIdx) : trimmed;

  const version = net.isIP(clean);
  if (version === 4) {
    const n = ipv4ToInt(clean);
    if (n === null) return true;
    const a = (n >>> 24) & 0xff;
    const b = (n >>> 16) & 0xff;

    if (a === 0) return true; // 0.0.0.0/8
    if (a === 10) return true; // 10.0.0.0/8
    if (a === 127) return true; // 127.0.0.0/8 loopback
    if (a === 169 && b === 254) return true; // 169.254.0.0/16 link-local & cloud metadata
    if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12
    if (a === 192 && b === 168) return true; // 192.168.0.0/16
    if (a === 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 CGNAT
    if (a >= 224) return true; // multicast & reserved
    return false;
  }

  if (version === 6) {
    if (clean === '::' || clean === '::1') return true;
    // IPv4-mapped IPv6: ::ffff:127.0.0.1 或 ::ffff:7f00:1
    if (clean.startsWith('::ffff:')) {
      const mapped = clean.slice(7);
      if (net.isIP(mapped) === 4) return isPrivateOrReservedIP(mapped);
      const hexParts = mapped.split(':');
      if (hexParts.length === 2) {
        const hi = parseInt(hexParts[0], 16);
        const lo = parseInt(hexParts[1], 16);
        if (!Number.isNaN(hi) && !Number.isNaN(lo)) {
          const v4 = `${(hi >> 8) & 0xff}.${hi & 0xff}.${(lo >> 8) & 0xff}.${lo & 0xff}`;
          return isPrivateOrReservedIP(v4);
        }
      }
      return true;
    }
    const firstHextet = parseInt(clean.split(':')[0] || '0', 16);
    if ((firstHextet & 0xfe00) === 0xfc00) return true; // fc00::/7 ULA
    if ((firstHextet & 0xffc0) === 0xfe80) return true; // fe80::/10 link-local
    if ((firstHextet & 0xff00) === 0xff00) return true; // ff00::/8 multicast
    return false;
  }

  return true;
}

/**
 * 校验目标 URL 是否安全（防 SSRF）：
 * - 仅允许 http/https；
 * - 拒绝 localhost / 元数据域名 / 内网与环回 IP；
 * - 对域名进行 DNS 解析并校验全部返回 IP。
 */
export async function assertSafeUrl(rawUrl: string, options: SafeUrlOptions = {}): Promise<URL> {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error(`无效 URL: ${rawUrl}`);
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`不允许的 URL 协议 "${parsed.protocol}"，仅支持 http:// 或 https://`);
  }

  const hostname = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (!hostname) {
    throw new Error('URL 缺少主机名');
  }

  if (options.allowHosts?.has(hostname)) {
    return parsed;
  }

  if (
    BLOCKED_HOSTNAMES.has(hostname) ||
    hostname.endsWith('.local') ||
    hostname.endsWith('.localhost') ||
    hostname.endsWith('.internal')
  ) {
    throw new Error(`SSRF 拦截：禁止访问本地或内网主机 "${hostname}"`);
  }

  if (net.isIP(hostname) !== 0) {
    if (isPrivateOrReservedIP(hostname)) {
      throw new Error(`SSRF 拦截：禁止访问私有或保留 IP "${hostname}"`);
    }
    return parsed;
  }

  const lookup =
    options.lookupFn ??
    (async (host: string) => dns.lookup(host, { all: true }));

  let records: Array<{ address: string; family: number }>;
  try {
    records = await lookup(hostname);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`DNS 解析失败 (${hostname}): ${msg}`);
  }

  if (!records || records.length === 0) {
    throw new Error(`DNS 未返回有效地址: ${hostname}`);
  }

  for (const rec of records) {
    if (isPrivateOrReservedIP(rec.address)) {
      throw new Error(`SSRF 拦截：域名 "${hostname}" 解析到私有/保留地址 "${rec.address}"`);
    }
  }

  return parsed;
}

export interface SafeFetchOptions extends SafeUrlOptions {
  headers?: Record<string, string>;
  timeoutMs?: number;
  maxRedirects?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}

/**
 * 带 SSRF 校验与安全重定向跟随的 fetch：
 * 每一跳 3xx 重定向都会重新通过 assertSafeUrl 校验，防止公网域名 302 跳转至内网元数据地址。
 */
export async function safeFetch(rawUrl: string, options: SafeFetchOptions = {}): Promise<Response> {
  const maxRedirects = options.maxRedirects ?? 5;
  const timeoutMs = options.timeoutMs ?? 10_000;
  const fetchFn = options.fetchImpl ?? fetch;

  let currentUrl = rawUrl;
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  const combinedSignal = options.signal
    ? AbortSignal.any([options.signal, timeoutSignal])
    : timeoutSignal;

  for (let hop = 0; hop <= maxRedirects; hop++) {
    const safeUrl = await assertSafeUrl(currentUrl, options);
    const res = await fetchFn(safeUrl.toString(), {
      headers: options.headers,
      redirect: 'manual',
      signal: combinedSignal,
    });

    if (res.status >= 300 && res.status < 400) {
      const location = res.headers.get('location');
      if (!location) return res;
      if (hop === maxRedirects) {
        throw new Error(`重定向次数超过上限 (${maxRedirects})`);
      }
      currentUrl = new URL(location, safeUrl).toString();
      continue;
    }

    return res;
  }

  throw new Error(`重定向次数超过上限 (${maxRedirects})`);
}
