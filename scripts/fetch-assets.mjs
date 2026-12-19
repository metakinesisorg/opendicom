#!/usr/bin/env node
/**
 * Fetch and SHA-256 verify large AI weights and CC-BY clinical DICOM sample packs
 * declared in public/manifest.json so the Git repository stays lightweight (<2 MB).
 *
 * Usage:
 *   node scripts/fetch-assets.mjs                 # download missing models & samples
 *   node scripts/fetch-assets.mjs --models-only   # download only AI model weights
 *   node scripts/fetch-assets.mjs --samples-only  # download only clinical sample ZIPs
 *   node scripts/fetch-assets.mjs --verify        # verify SHA-256 of existing local files
 *   KINESIS_ASSET_MIRROR=https://... node scripts/fetch-assets.mjs
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const publicDir = path.join(rootDir, 'public');
const manifestPath = path.join(publicDir, 'manifest.json');

const args = new Set(process.argv.slice(2));
const modelsOnly = args.has('--models-only');
const samplesOnly = args.has('--samples-only');
const verifyOnly = args.has('--verify');

function sha256File(filePath) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const stream = fs.createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('end', () => resolve(hash.digest('hex')));
    stream.on('error', reject);
  });
}

async function downloadFile(url, destPath) {
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} ${resp.statusText} for ${url}`);
  }
  const buf = Buffer.from(await resp.arrayBuffer());
  fs.writeFileSync(destPath, buf);
  return buf.length;
}

async function main() {
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const baseUrl = (process.env.KINESIS_ASSET_MIRROR || manifest.defaultMirrorBaseUrl).replace(/\/+$/, '');

  const entries = [];
  if (!samplesOnly) entries.push(...(manifest.models ?? []));
  if (!modelsOnly) entries.push(...(manifest.samples ?? []));

  let okCount = 0;
  let downloadedCount = 0;
  let failedCount = 0;

  for (const entry of entries) {
    const dest = path.join(publicDir, entry.path);
    const exists = fs.existsSync(dest);

    if (exists) {
      const actualHash = await sha256File(dest);
      if (actualHash === entry.sha256) {
        console.log(`  [ok] ${entry.path} (${(entry.bytes / 1048576).toFixed(2)} MB)`);
        okCount++;
        continue;
      }
      if (verifyOnly) {
        console.error(`  [MISMATCH] ${entry.path}: expected ${entry.sha256}, got ${actualHash}`);
        failedCount++;
        continue;
      }
      console.warn(`  [re-fetch] ${entry.path} checksum mismatch, re-downloading...`);
    } else if (verifyOnly) {
      console.warn(`  [missing] ${entry.path}`);
      failedCount++;
      continue;
    }

    const url = `${baseUrl}/${entry.path}`;
    process.stdout.write(`  [fetch] ${entry.path} (${(entry.bytes / 1048576).toFixed(2)} MB)... `);
    try {
      await downloadFile(url, dest);
      const actualHash = await sha256File(dest);
      if (actualHash !== entry.sha256) {
        fs.unlinkSync(dest);
        throw new Error(`SHA-256 mismatch (expected ${entry.sha256}, got ${actualHash})`);
      }
      console.log('verified');
      downloadedCount++;
    } catch (err) {
      console.log(`FAILED (${err instanceof Error ? err.message : String(err)})`);
      failedCount++;
    }
  }

  console.log(`\nSummary: ${okCount} verified, ${downloadedCount} downloaded, ${failedCount} failed.`);
  if (failedCount > 0) process.exit(1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
