// Builds the frontend and refreshes NETLIFY_READY. Optional origin: argument or PUBLIC_API_ORIGIN.
import { execSync } from 'node:child_process';
import { cpSync, existsSync, lstatSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const front = join(root, 'frontend'), dist = join(front, 'dist'), out = join(root, 'NETLIFY_READY');
const valid = v => { try { const u = new URL(v); return u.protocol === 'https:' && u.origin === v.toLowerCase(); } catch { return false; } };

if (existsSync(out) && lstatSync(out).isSymbolicLink()) throw new Error('NETLIFY_READY must be a real folder.');
let origin = (process.argv[2] ?? process.env.PUBLIC_API_ORIGIN ?? '').trim().replace(/\/+$/, '');
if (origin && !valid(origin)) { console.error('API origin must look like https://api.example.com'); process.exit(2); }
if (!origin) {
  try {
    const kept = JSON.parse(readFileSync(join(out, 'config.json'), 'utf8').replace(/^\uFEFF/, '')).apiBaseUrl?.trim().replace(/\/+$/, '');
    if (kept && valid(kept)) origin = kept;
  } catch { /* first build, or unusable config */ }
}
if (!existsSync(join(front, 'node_modules', 'vite'))) execSync('npm ci --no-fund --no-audit', { cwd: front, stdio: 'inherit' });
execSync('npm run build', { cwd: front, stdio: 'inherit' });

mkdirSync(out, { recursive: true });
for (const name of ['assets', 'index.html', 'icon.svg', '_headers', 'config.json']) rmSync(join(out, name), { recursive: true, force: true });
cpSync(dist, out, { recursive: true });
writeFileSync(join(out, 'config.json'), JSON.stringify({ apiBaseUrl: origin }, null, 2) + '\n');
writeFileSync(join(out, '_headers'), `/*
  Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self' https:; media-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'
  X-Content-Type-Options: nosniff
  Referrer-Policy: no-referrer
  X-Frame-Options: DENY
/config.json
  Cache-Control: no-store
`);
const html = readFileSync(join(out, 'index.html'), 'utf8');
for (const [, ref] of html.matchAll(/(?:src|href)="(\/[^"]+)"/g)) if (!existsSync(join(out, ref))) throw new Error(`Missing asset ${ref}`);
console.log(`NETLIFY_READY: ${out}\napiBaseUrl: ${origin || '(not configured)'}`);
