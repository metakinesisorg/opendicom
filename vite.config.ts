import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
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
