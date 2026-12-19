/**
 * WebGPU Device & Adapter Initialization for Kinesis DICOM
 * Requests high-performance adapter, maximum safe limits, optional shader-f16
 * (keeping WGSL shaders pure f32 for universal compatibility), and clean error hooks.
 */

export interface WebGPUContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  preferredFormat: GPUTextureFormat;
  supportsF16: boolean;
  supportsTier1Unorm: boolean;
  adapterLabel: string;
  maxTextureDimension3D: number;
  maxStorageBufferBindingSize: number;
}

function buildAdapterLabel(adapter: GPUAdapter): string {
  const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
  if (!info) {
    return 'WebGPU GPU Adapter';
  }
  const parts = [info.vendor, info.architecture, info.device, info.description]
    .map((s) => (typeof s === 'string' ? s.trim() : ''))
    .filter((s) => s.length > 0);
  const uniqueParts = Array.from(new Set(parts));
  return uniqueParts.length > 0 ? uniqueParts.join(' · ') : 'WebGPU GPU Adapter';
}

export async function initWebGPU(): Promise<WebGPUContext> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
    throw new Error(
      'WebGPU is not supported in this browser. Please use a recent Chrome, Edge, or Safari with WebGPU enabled.',
    );
  }

  let adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) {
    adapter = await navigator.gpu.requestAdapter();
  }
  if (!adapter) {
    throw new Error('Failed to acquire a WebGPU GPUAdapter. Hardware acceleration may be disabled.');
  }

  const supportsF16 = adapter.features.has('shader-f16');
  // texture-formats-tier1 is an emerging feature name; check defensively.
  const supportsTier1Unorm = (adapter.features as Set<string>).has('texture-formats-tier1');

  const requiredFeatures: GPUFeatureName[] = [];
  if (supportsF16) {
    requiredFeatures.push('shader-f16');
  }

  const adapterLimits = adapter.limits;
  const requiredLimits: Record<string, number> = {
    maxBufferSize: adapterLimits.maxBufferSize,
    maxStorageBufferBindingSize: adapterLimits.maxStorageBufferBindingSize,
    maxTextureDimension3D: adapterLimits.maxTextureDimension3D,
    maxTextureDimension2D: adapterLimits.maxTextureDimension2D,
    maxComputeWorkgroupStorageSize: adapterLimits.maxComputeWorkgroupStorageSize,
  };

  let device: GPUDevice;
  try {
    device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits,
    });
  } catch (err) {
    console.warn('[WebGPU] High-limit device request failed, falling back to default limits:', err);
    device = await adapter.requestDevice({
      requiredFeatures,
    });
  }

  device.addEventListener('uncapturederror', (event) => {
    const gpuErr = (event as GPUUncapturedErrorEvent).error;
    console.error('[WebGPU Uncaptured Error]', gpuErr?.message ?? gpuErr);
  });

  device.lost.then((lostInfo) => {
    console.warn(`[WebGPU Device Lost] reason=${lostInfo.reason}: ${lostInfo.message}`);
  });

  const preferredFormat = navigator.gpu.getPreferredCanvasFormat();
  const adapterLabel = buildAdapterLabel(adapter);

  return {
    adapter,
    device,
    preferredFormat,
    supportsF16,
    supportsTier1Unorm,
    adapterLabel,
    maxTextureDimension3D: device.limits.maxTextureDimension3D,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
  };
}
