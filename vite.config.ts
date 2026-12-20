import { readFileSync } from 'node:fs';
import { defineConfig, type Plugin } from 'vite';

function minifyWgsl(source: string): string {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/\/\/[^\n]*/g, '')
    .split('\n')
    .map((line) => line.trim().replace(/\s+/g, ' '))
    .filter((line) => line.length > 0)
    .join('\n');
}

function wgslMinifyPlugin(): Plugin {
  return {
    name: 'kinesis-wgsl-minify',
    enforce: 'pre',
    load(id) {
      if (!id.endsWith('.wgsl?raw')) return null;
      const filePath = id.slice(0, -4);
      const raw = readFileSync(filePath, 'utf8');
      return `export default ${JSON.stringify(minifyWgsl(raw))};`;
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [wgslMinifyPlugin()],
  server: {
    headers: {
      // Enable SharedArrayBuffer when available while remaining iframe-safe in fallback
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
  optimizeDeps: {
    exclude: [
      '@cornerstonejs/codec-openjph',
      '@cornerstonejs/codec-charls',
      '@cornerstonejs/codec-openjpeg',
      '@cornerstonejs/codec-libjpeg-turbo-8bit',
      'onnxruntime-web',
      'onnxruntime-web/webgpu',
    ],
  },
  worker: {
    format: 'es',
  },
  assetsInclude: ['**/*.wgsl', '**/*.wasm'],
});
