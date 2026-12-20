#!/usr/bin/env node
/**
 * Build a self-contained offline portable folder (release/kinesis-dicom-portable/)
 * that users can copy directly into their personal medical records folder or USB drive.
 * Includes a tiny zero-dependency local HTTP server with COOP/COEP headers for macOS,
 * Linux, and Windows (double-click launch, 100% offline, zero external requests).
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const distDir = path.join(rootDir, 'dist');
const outDir = path.join(rootDir, 'release', 'kinesis-dicom-portable');
const appDir = path.join(outDir, 'app');

if (!fs.existsSync(distDir)) {
  console.error('dist/ not found. Run "pnpm run build" first.');
  process.exit(1);
}

fs.rmSync(outDir, { recursive: true, force: true });
fs.mkdirSync(appDir, { recursive: true });

// Copy dist/ excluding large showcase sample ZIPs (keep app + meshnet18.safetensors + optional SlimSAM if present)
function copyDir(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, entry.name);
    const d = path.join(dst, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === 'samples') continue;
      copyDir(s, d);
    } else {
      // Skip 63 MB TotalSeg unless explicitly requested via --include-totalseg
      if (entry.name === 'totalseg_3mm_webgpu.onnx' && !process.argv.includes('--include-totalseg')) {
        continue;
      }
      fs.copyFileSync(s, d);
    }
  }
}

copyDir(distDir, appDir);

// Zero-dependency offline local server with COOP/COEP headers
const serverJs = `#!/usr/bin/env node
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { exec } = require('node:child_process');

const appDir = path.join(__dirname, 'app');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.onnx': 'application/octet-stream',
  '.safetensors': 'application/octet-stream',
};

const server = http.createServer((req, res) => {
  const reqPath = decodeURIComponent((req.url || '/').split('?')[0]);
  let filePath = path.join(appDir, reqPath === '/' ? 'index.html' : reqPath);
  if (!filePath.startsWith(appDir)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }
  if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    filePath = path.join(appDir, 'index.html');
  }
  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, {
    'Content-Type': MIME[ext] || 'application/octet-stream',
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'credentialless',
    'Cache-Control': 'no-cache',
  });
  fs.createReadStream(filePath).pipe(res);
});

server.listen(0, '127.0.0.1', () => {
  const { port } = server.address();
  const url = 'http://127.0.0.1:' + port + '/';
  console.log('Kinesis DICOM Offline Viewer running at ' + url);
  console.log('Press Ctrl+C to quit. All scans stay 100% local on this computer.');
  const cmd = process.platform === 'darwin' ? 'open' : process.platform === 'win32' ? 'start ""' : 'xdg-open';
  exec(cmd + ' ' + url);
});
`;

fs.writeFileSync(path.join(outDir, 'serve-offline.cjs'), serverJs, { mode: 0o755 });
fs.writeFileSync(
  path.join(outDir, 'Open-Kinesis-macOS.command'),
  `#!/bin/sh\ncd "$(dirname "$0")"\nnode ./serve-offline.cjs\n`,
  { mode: 0o755 },
);
fs.writeFileSync(
  path.join(outDir, 'Open-Kinesis-Windows.bat'),
  `@echo off\ncd /d "%~dp0"\nnode serve-offline.cjs\n`,
);
fs.writeFileSync(
  path.join(outDir, 'README-OFFLINE.txt'),
  `Kinesis DICOM - Offline Portable Viewer\n\n` +
    `Store this folder alongside your personal DICOM CDs or medical records.\n` +
    `All viewing, 3D path tracing, and local AI run strictly on your device with no internet.\n\n` +
    `How to open:\n` +
    `  macOS:   Double-click Open-Kinesis-macOS.command\n` +
    `  Windows: Double-click Open-Kinesis-Windows.bat\n` +
    `  Linux:   node ./serve-offline.cjs\n\n` +
    `Requires Node.js 18+ and Chrome/Edge 113+ or Safari 18+.\n`,
);

console.log('Built portable offline archive at:', outDir);
