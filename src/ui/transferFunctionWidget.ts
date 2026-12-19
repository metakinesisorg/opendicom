import type { TransferFunctionControlPoint, TransferFunctionPreset, Vec3 } from '../core/types';

type ScalarArray = Float32Array | Int16Array | Uint8Array;
type PointsChangeCallback = (points: TransferFunctionControlPoint[]) => void;

export interface TransferFunctionWidgetOptions {
  onPointsChange?: PointsChangeCallback;
}

const TICK_VALUES = [-1000, -500, 0, 500, 1000];
const BIN_COUNT = 256;
const MAX_SAMPLES = 75000;
const HIT_RADIUS_PX = 12;

const MAUVE = '#c495b4';
const MAUVE_HALO = 'rgba(196, 149, 180, 0.28)';
const MAUVE_HALO_ACTIVE = 'rgba(196, 149, 180, 0.38)';
const MAUVE_BORDER = 'rgba(196, 149, 180, 0.65)';

const PAD = { top: 12, right: 10, bottom: 18, left: 10 } as const;

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);

/**
 * Crisp high-DPI interactive transfer-function editor.
 * Renders a log-scaled scalar histogram behind a direct-manipulation
 * color-coded opacity curve across the preset's [domainMin, domainMax] mapping.
 */
export class TransferFunctionWidget {
  private readonly container: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private resizeObserver: ResizeObserver | null = null;
  private onPointsChange: PointsChangeCallback | null = null;

  private scalars: ScalarArray | null = null;
  private preset: TransferFunctionPreset | null = null;
  private points: TransferFunctionControlPoint[] = [];
  private histogram: Float32Array | null = null;
  private histScalars: ScalarArray | null = null;
  private histDomainMin = Number.NaN;
  private histDomainMax = Number.NaN;

  private hoveredPoint: TransferFunctionControlPoint | null = null;
  private draggedPoint: TransferFunctionControlPoint | null = null;
  private activePointerId: number | null = null;
  private isCanvasHovered = false;

  private cssWidth = 0;
  private cssHeight = 0;
  private dpr = 1;

  constructor(container: HTMLElement, options?: TransferFunctionWidgetOptions) {
    this.container = container;
    this.onPointsChange = options?.onPointsChange ?? null;

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'kinesis-tf-widget__canvas';
    this.canvas.style.touchAction = 'none';
    this.canvas.style.userSelect = 'none';
    this.canvas.setAttribute('role', 'img');
    this.canvas.setAttribute('aria-label', 'Interactive opacity transfer function and histogram');

    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('TransferFunctionWidget: 2D canvas context unavailable');
    this.ctx = ctx;

    container.classList.add('kinesis-tf-widget');
    container.appendChild(this.canvas);

    this.canvas.addEventListener('pointerenter', this.handlePointerEnter);
    this.canvas.addEventListener('pointerleave', this.handlePointerLeave);
    this.canvas.addEventListener('pointerdown', this.handlePointerDown);
    this.canvas.addEventListener('pointermove', this.handlePointerMove);
    this.canvas.addEventListener('pointerup', this.handlePointerUp);
    this.canvas.addEventListener('pointercancel', this.handlePointerCancel);
    this.canvas.addEventListener('dblclick', this.handleDoubleClick);
    this.canvas.addEventListener('contextmenu', this.handleContextMenu);

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.render());
      this.resizeObserver.observe(container);
    }

    this.render();
  }

  setOnPointsChange(cb: PointsChangeCallback): void {
    this.onPointsChange = cb;
  }

  setData(scalars: Float32Array | Int16Array | Uint8Array | null, preset: TransferFunctionPreset): void {
    const nextScalars = scalars && scalars.length > 0 ? scalars : null;
    const needsHistogram =
      nextScalars !== this.histScalars ||
      preset.domainMin !== this.histDomainMin ||
      preset.domainMax !== this.histDomainMax;

    const prevDragged = this.draggedPoint;
    const prevHovered = this.hoveredPoint;

    this.scalars = nextScalars;
    this.preset = preset;
    this.points = preset.points.map((p) => this.clonePoint(p)).sort((a, b) => a.scalar - b.scalar);

    if (prevDragged) {
      this.draggedPoint = this.findClosestByValue(prevDragged.scalar, prevDragged.opacity);
    }
    if (prevHovered) {
      this.hoveredPoint = this.draggedPoint ?? this.findClosestByValue(prevHovered.scalar, prevHovered.opacity);
    }

    if (needsHistogram) {
      this.histogram = this.buildHistogram();
      this.histScalars = nextScalars;
      this.histDomainMin = preset.domainMin;
      this.histDomainMax = preset.domainMax;
    }

    this.render();
  }

  destroy(): void {
    this.releaseActivePointerCapture();

    this.canvas.removeEventListener('pointerenter', this.handlePointerEnter);
    this.canvas.removeEventListener('pointerleave', this.handlePointerLeave);
    this.canvas.removeEventListener('pointerdown', this.handlePointerDown);
    this.canvas.removeEventListener('pointermove', this.handlePointerMove);
    this.canvas.removeEventListener('pointerup', this.handlePointerUp);
    this.canvas.removeEventListener('pointercancel', this.handlePointerCancel);
    this.canvas.removeEventListener('dblclick', this.handleDoubleClick);
    this.canvas.removeEventListener('contextmenu', this.handleContextMenu);

    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.onPointsChange = null;
    this.hoveredPoint = null;
    this.draggedPoint = null;
    this.canvas.remove();
    this.container.classList.remove('kinesis-tf-widget');
  }

  // --------------------------------------------------------------------------
  // Pointer Interaction
  // --------------------------------------------------------------------------

  private readonly handlePointerEnter = (): void => {
    this.isCanvasHovered = true;
    this.render();
  };

  private readonly handlePointerLeave = (): void => {
    this.isCanvasHovered = false;
    if (!this.draggedPoint) {
      this.hoveredPoint = null;
      this.updateCursor();
    }
    this.render();
  };

  private readonly handlePointerDown = (e: PointerEvent): void => {
    if (!this.preset) return;
    if (e.button !== 0) return;

    const { x, y } = this.getCanvasPoint(e);
    const hit = this.findNearestPoint(x, y);
    if (!hit) return;

    // Shift+Click deletes an interior control point (keeping at least 2 endpoints)
    if (e.shiftKey) {
      e.preventDefault();
      this.deleteInteriorPoint(hit.index);
      return;
    }

    e.preventDefault();
    this.draggedPoint = hit.point;
    this.hoveredPoint = hit.point;
    this.activePointerId = e.pointerId;
    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer capture is unavailable in synthetic test environments
    }

    this.updateCursor();
    this.render();
  };

  private readonly handlePointerMove = (e: PointerEvent): void => {
    const preset = this.preset;
    if (!preset) return;

    const { x, y } = this.getCanvasPoint(e);

    if (this.draggedPoint) {
      const { scalar, opacity } = this.canvasToDomain(x, y, preset);
      this.draggedPoint.scalar = scalar;
      this.draggedPoint.opacity = opacity;
      this.points.sort((a, b) => a.scalar - b.scalar);
      this.hoveredPoint = this.draggedPoint;
      this.updateCursor();
      this.render();
      this.emitPointsChange();
      return;
    }

    const hit = this.findNearestPoint(x, y);
    const nextHover = hit ? hit.point : null;
    if (nextHover !== this.hoveredPoint) {
      this.hoveredPoint = nextHover;
      this.updateCursor();
      this.render();
    }
  };

  private readonly handlePointerUp = (e: PointerEvent): void => {
    if (!this.draggedPoint) return;
    if (this.activePointerId === null || this.activePointerId === e.pointerId) {
      this.releaseActivePointerCapture();
      this.draggedPoint = null;
      const { x, y } = this.getCanvasPoint(e);
      const hit = this.findNearestPoint(x, y);
      this.hoveredPoint = this.isCanvasHovered && hit ? hit.point : null;
      this.updateCursor();
      this.render();
    }
  };

  private readonly handlePointerCancel = (): void => {
    if (!this.draggedPoint) return;
    this.releaseActivePointerCapture();
    this.draggedPoint = null;
    this.hoveredPoint = null;
    this.updateCursor();
    this.render();
  };

  private readonly handleDoubleClick = (e: MouseEvent): void => {
    const preset = this.preset;
    if (!preset) return;

    const { x, y } = this.getCanvasPoint(e);
    if (this.findNearestPoint(x, y)) return;

    e.preventDefault();
    const { scalar, opacity } = this.canvasToDomain(x, y, preset);
    const { color, roughness } = this.interpolateAttributesAt(scalar);

    const newPoint: TransferFunctionControlPoint = { scalar, color, opacity };
    if (roughness !== undefined) {
      newPoint.roughness = roughness;
    }

    this.points.push(newPoint);
    this.points.sort((a, b) => a.scalar - b.scalar);
    this.hoveredPoint = newPoint;
    this.updateCursor();
    this.render();
    this.emitPointsChange();
  };

  private readonly handleContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
    if (!this.preset) return;

    const { x, y } = this.getCanvasPoint(e);
    const hit = this.findNearestPoint(x, y);
    if (!hit) return;

    this.deleteInteriorPoint(hit.index);
  };

  private deleteInteriorPoint(index: number): void {
    if (this.points.length <= 2) return;
    if (index <= 0 || index >= this.points.length - 1) return;

    const [removed] = this.points.splice(index, 1);
    if (this.draggedPoint === removed) {
      this.releaseActivePointerCapture();
      this.draggedPoint = null;
    }
    if (this.hoveredPoint === removed) {
      this.hoveredPoint = null;
    }
    this.updateCursor();
    this.render();
    this.emitPointsChange();
  }

  private releaseActivePointerCapture(): void {
    if (this.activePointerId !== null) {
      try {
        if (this.canvas.hasPointerCapture(this.activePointerId)) {
          this.canvas.releasePointerCapture(this.activePointerId);
        }
      } catch {
        // Ignore if already released
      }
      this.activePointerId = null;
    }
  }

  private updateCursor(): void {
    if (this.draggedPoint) {
      this.canvas.style.cursor = 'grabbing';
    } else if (this.hoveredPoint) {
      this.canvas.style.cursor = 'grab';
    } else {
      this.canvas.style.cursor = 'default';
    }
  }

  private emitPointsChange(): void {
    if (!this.onPointsChange) return;
    this.onPointsChange(this.points.map((p) => this.clonePoint(p)));
  }

  // --------------------------------------------------------------------------
  // Geometry & Data Helpers
  // --------------------------------------------------------------------------

  private getPlotBounds(): {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    plotW: number;
    plotH: number;
  } {
    const width = this.cssWidth || Math.min(1024, Math.round(this.container.clientWidth || 240));
    const height = this.cssHeight || Math.min(240, Math.round(this.container.clientHeight || 108));
    const x0 = PAD.left;
    const y0 = PAD.top;
    const x1 = Math.max(x0 + 8, width - PAD.right);
    const y1 = Math.max(y0 + 8, height - PAD.bottom);
    return { x0, y0, x1, y1, plotW: x1 - x0, plotH: y1 - y0 };
  }

  private getCanvasPoint(e: MouseEvent | PointerEvent): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  }

  private canvasToDomain(
    x: number,
    y: number,
    preset: TransferFunctionPreset,
  ): { scalar: number; opacity: number } {
    const { x0, y1, plotW, plotH } = this.getPlotBounds();
    const lo = preset.domainMin;
    const hi = preset.domainMax;
    const span = Math.max(1e-5, hi - lo);
    const t = clamp01((x - x0) / plotW);
    const scalar = Math.min(hi, Math.max(lo, lo + t * span));
    const opacity = clamp01((y1 - y) / plotH);
    return { scalar, opacity };
  }

  private findNearestPoint(
    x: number,
    y: number,
  ): { point: TransferFunctionControlPoint; index: number } | null {
    const preset = this.preset;
    if (!preset || this.points.length === 0) return null;

    const { x0, y1, plotW, plotH } = this.getPlotBounds();
    const lo = preset.domainMin;
    const span = Math.max(1e-5, preset.domainMax - lo);

    let bestIndex = -1;
    let bestDistSq = HIT_RADIUS_PX * HIT_RADIUS_PX;

    for (let i = 0; i < this.points.length; i++) {
      const p = this.points[i];
      const px = x0 + clamp01((p.scalar - lo) / span) * plotW;
      const py = y1 - clamp01(p.opacity) * plotH;
      const dx = x - px;
      const dy = y - py;
      const distSq = dx * dx + dy * dy;
      if (distSq <= bestDistSq) {
        bestDistSq = distSq;
        bestIndex = i;
      }
    }

    if (bestIndex === -1) return null;
    return { point: this.points[bestIndex], index: bestIndex };
  }

  private findClosestByValue(scalar: number, opacity: number): TransferFunctionControlPoint | null {
    if (this.points.length === 0) return null;
    const preset = this.preset;
    const span = preset ? Math.max(1e-5, preset.domainMax - preset.domainMin) : 1;

    let best = this.points[0];
    let bestScore = Number.POSITIVE_INFINITY;
    for (const p of this.points) {
      const ds = (p.scalar - scalar) / span;
      const doVal = p.opacity - opacity;
      const score = ds * ds + doVal * doVal;
      if (score < bestScore) {
        bestScore = score;
        best = p;
      }
    }
    return best;
  }

  private clonePoint(p: TransferFunctionControlPoint): TransferFunctionControlPoint {
    const cloned: TransferFunctionControlPoint = {
      scalar: p.scalar,
      color: [p.color[0], p.color[1], p.color[2]],
      opacity: p.opacity,
    };
    if (p.roughness !== undefined) {
      cloned.roughness = p.roughness;
    }
    return cloned;
  }

  private interpolateAttributesAt(scalar: number): { color: Vec3; roughness?: number } {
    const pts = this.points;
    if (pts.length === 0) return { color: [0.85, 0.85, 0.9] };
    if (scalar <= pts[0].scalar) {
      return { color: [...pts[0].color] as Vec3, roughness: pts[0].roughness };
    }
    const last = pts[pts.length - 1];
    if (scalar >= last.scalar) {
      return { color: [...last.color] as Vec3, roughness: last.roughness };
    }

    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      if (scalar >= a.scalar && scalar <= b.scalar) {
        const u = clamp01((scalar - a.scalar) / Math.max(1e-5, b.scalar - a.scalar));
        const color: Vec3 = [
          a.color[0] + (b.color[0] - a.color[0]) * u,
          a.color[1] + (b.color[1] - a.color[1]) * u,
          a.color[2] + (b.color[2] - a.color[2]) * u,
        ];
        const roughness =
          a.roughness !== undefined && b.roughness !== undefined
            ? a.roughness + (b.roughness - a.roughness) * u
            : (a.roughness ?? b.roughness);
        return { color, roughness };
      }
    }

    return { color: [...last.color] as Vec3, roughness: last.roughness };
  }

  /** Log-scaled, max-normalized histogram over the preset domain. */
  private buildHistogram(): Float32Array | null {
    const { scalars, preset } = this;
    if (!scalars || !preset) return null;

    const lo = preset.domainMin;
    const span = Math.max(1e-5, preset.domainMax - lo);
    const counts = new Float32Array(BIN_COUNT);
    const stride = Math.max(1, Math.floor(scalars.length / MAX_SAMPLES));

    let peak = 0;
    for (let i = 0; i < scalars.length; i += stride) {
      const t = (scalars[i] - lo) / span;
      if (t < 0 || t >= 1) continue;
      const bin = Math.min(BIN_COUNT - 1, (t * BIN_COUNT) | 0);
      counts[bin] += 1;
      if (counts[bin] > peak) peak = counts[bin];
    }
    if (peak <= 0) return null;

    const logPeak = Math.log1p(peak);
    const normalized = new Float32Array(BIN_COUNT);
    for (let i = 0; i < BIN_COUNT; i++) {
      normalized[i] = Math.log1p(counts[i]) / logPeak;
    }
    return normalized;
  }

  private opacityAt(scalar: number): number {
    const pts = this.points;
    if (pts.length === 0) return 0;
    if (scalar <= pts[0].scalar) return pts[0].opacity;
    const last = pts[pts.length - 1];
    if (scalar >= last.scalar) return last.opacity;

    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      if (scalar >= a.scalar && scalar <= b.scalar) {
        const u = (scalar - a.scalar) / Math.max(1e-5, b.scalar - a.scalar);
        return a.opacity + (b.opacity - a.opacity) * u;
      }
    }
    return last.opacity;
  }

  private colorCss(color: Vec3, alpha: number): string {
    const c = (v: number): number => Math.round(clamp01(v) * 255);
    return `rgba(${c(color[0])}, ${c(color[1])}, ${c(color[2])}, ${alpha})`;
  }

  private unitLabel(preset: TransferFunctionPreset): string {
    if (preset.modality === 'CT') return 'HU';
    if (preset.modality === 'PT') return 'SUV';
    return 'SI';
  }

  private formatPointReadout(point: TransferFunctionControlPoint, preset: TransferFunctionPreset): string {
    const span = Math.abs(preset.domainMax - preset.domainMin);
    const scalarStr = span < 20 ? point.scalar.toFixed(1) : `${Math.round(point.scalar)}`;
    return `${scalarStr} ${this.unitLabel(preset)} · α ${clamp01(point.opacity).toFixed(2)}`;
  }

  // --------------------------------------------------------------------------
  // Rendering
  // --------------------------------------------------------------------------

  private render(): void {
    const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
    const width = Math.min(1024, Math.round(this.container.clientWidth || 240));
    const height = Math.min(240, Math.round(this.container.clientHeight || 108));

    if (width !== this.cssWidth || height !== this.cssHeight || dpr !== this.dpr) {
      this.cssWidth = width;
      this.cssHeight = height;
      this.dpr = dpr;
      this.canvas.width = Math.max(1, Math.round(width * dpr));
      this.canvas.height = Math.max(1, Math.round(height * dpr));
    }

    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const x0 = PAD.left;
    const y0 = PAD.top;
    const x1 = Math.max(x0 + 8, width - PAD.right);
    const y1 = Math.max(y0 + 8, height - PAD.bottom);
    const plotW = x1 - x0;
    const plotH = y1 - y0;

    /** Snap a coordinate to a device pixel and place it on a half-pixel for hairlines. */
    const snap = (v: number): number => Math.round(v * this.dpr) / this.dpr + 0.5 / this.dpr;

    // Opacity grid
    ctx.lineWidth = 1 / this.dpr;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    for (let k = 1; k <= 4; k++) {
      const y = snap(y0 + (k / 4) * plotH);
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x1, y);
      ctx.stroke();
    }

    const preset = this.preset;
    if (!preset) {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.18)';
      ctx.font = "9px 'IBM Plex Mono', monospace";
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('NO TRANSFER FUNCTION', (x0 + x1) / 2, (y0 + y1) / 2);
      this.drawFrameBaseline(snap, x0, x1, y1);
      return;
    }

    const lo = preset.domainMin;
    const span = Math.max(1e-5, preset.domainMax - lo);
    const xFor = (scalar: number): number => x0 + clamp01((scalar - lo) / span) * plotW;
    const yFor = (opacity: number): number => y1 - clamp01(opacity) * plotH;

    // Histogram (behind the curve)
    const histogram = this.histogram;
    if (histogram) {
      ctx.beginPath();
      ctx.moveTo(x0, y1);
      for (let i = 0; i < BIN_COUNT; i++) {
        const xa = x0 + (i / BIN_COUNT) * plotW;
        const xb = x0 + ((i + 1) / BIN_COUNT) * plotW;
        const yTop = y1 - histogram[i] * plotH;
        ctx.lineTo(xa, yTop);
        ctx.lineTo(xb, yTop);
      }
      ctx.lineTo(x1, y1);
      ctx.closePath();
      ctx.fillStyle = 'rgba(196, 200, 214, 0.10)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(196, 200, 214, 0.16)';
      ctx.stroke();
    }

    // Gradient across control-point colors
    const gradient = ctx.createLinearGradient(x0, 0, x1, 0);
    for (const p of this.points) {
      gradient.addColorStop(clamp01((p.scalar - lo) / span), this.colorCss(p.color, 1));
    }

    // Sample the curve at sub-pixel resolution
    const steps = Math.max(2, Math.round(plotW * 2));
    const curve = new Path2D();
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const x = x0 + t * plotW;
      const y = yFor(this.opacityAt(lo + t * span));
      if (i === 0) curve.moveTo(x, y);
      else curve.lineTo(x, y);
    }

    // Translucent fill beneath curve
    const area = new Path2D(curve);
    area.lineTo(x1, y1);
    area.lineTo(x0, y1);
    area.closePath();
    ctx.globalAlpha = 0.14;
    ctx.fillStyle = gradient;
    ctx.fill(area);
    ctx.globalAlpha = 1;

    // Curve stroke
    ctx.lineWidth = 1.5;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.strokeStyle = gradient;
    ctx.stroke(curve);

    // Control point knobs
    const activePoint = this.draggedPoint ?? this.hoveredPoint;
    for (const p of this.points) {
      const x = xFor(p.scalar);
      const y = yFor(p.opacity);
      const isDragged = p === this.draggedPoint;
      const isActive = p === activePoint;

      if (isActive) {
        // Warm mauve halo (#c495b4)
        ctx.beginPath();
        ctx.arc(x, y, isDragged ? 8.5 : 7, 0, Math.PI * 2);
        ctx.fillStyle = isDragged ? MAUVE_HALO_ACTIVE : MAUVE_HALO;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(x, y, isDragged ? 4 : 3.5, 0, Math.PI * 2);
        ctx.fillStyle = this.colorCss(p.color, 1);
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = MAUVE;
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.arc(x, y, this.isCanvasHovered ? 2.5 : 2, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(6, 7, 10, 0.9)';
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = this.isCanvasHovered
          ? 'rgba(255, 255, 255, 0.72)'
          : 'rgba(255, 255, 255, 0.55)';
        ctx.stroke();
      }
    }

    this.drawFrameBaseline(snap, x0, x1, y1);

    // Domain ticks (HU ticks for CT, evenly spaced intensity ticks for MR/other)
    const ticks =
      preset.modality === 'CT' && lo < -200
        ? TICK_VALUES
        : [0, 0.25, 0.5, 0.75, 1.0].map((t) => Math.round(lo + t * span));
    ctx.font = "8.5px 'IBM Plex Mono', monospace";
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const tick of ticks) {
      if (tick < lo || tick > preset.domainMax) continue;
      const x = snap(xFor(tick));
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.07)';
      ctx.beginPath();
      ctx.moveTo(x, y0);
      ctx.lineTo(x, y1);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
      ctx.beginPath();
      ctx.moveTo(x, y1);
      ctx.lineTo(x, y1 + 3);
      ctx.stroke();

      ctx.fillStyle = 'rgba(255, 255, 255, 0.34)';
      ctx.fillText(tick === 0 ? '0' : tick.toLocaleString('en-US'), x, y1 + 5);
    }

    // Domain labels
    ctx.fillStyle = 'rgba(255, 255, 255, 0.2)';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(this.unitLabel(preset), x0 + 1, y0 - 3);
    ctx.textAlign = 'right';
    ctx.fillText(`α ${preset.densityScale.toFixed(3)}`, x1 - 1, y0 - 3);

    // Inline mono pill readout at top-center when a control point is hovered or dragged
    if (activePoint) {
      this.drawReadoutPill(this.formatPointReadout(activePoint, preset), x0, y0, x1);
    }

    // Subtle bottom hint text only when hovered
    if (this.isCanvasHovered || this.draggedPoint) {
      ctx.font = "7.5px 'IBM Plex Mono', monospace";
      ctx.fillStyle = 'rgba(255, 255, 255, 0.26)';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(
        'Drag nodes · Dbl-click add · Right-click del',
        (x0 + x1) / 2,
        y1 - 3,
        Math.max(40, plotW - 8),
      );
    }
  }

  private drawReadoutPill(text: string, x0: number, y0: number, x1: number): void {
    const ctx = this.ctx;
    ctx.font = "8.5px 'IBM Plex Mono', monospace";
    const textW = ctx.measureText(text).width;
    const pillW = Math.min(x1 - x0 - 4, textW + 12);
    const pillH = 15;
    const pillX = (x0 + x1 - pillW) / 2;
    const pillY = y0 + 2;

    this.traceRoundedRect(pillX, pillY, pillW, pillH, 7.5);
    ctx.fillStyle = 'rgba(10, 12, 17, 0.88)';
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = MAUVE_BORDER;
    ctx.stroke();

    ctx.fillStyle = 'rgba(246, 238, 244, 0.94)';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, pillX + pillW / 2, pillY + pillH / 2 + 0.5, pillW - 6);
  }

  private traceRoundedRect(x: number, y: number, w: number, h: number, r: number): void {
    const ctx = this.ctx;
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  private drawFrameBaseline(
    snap: (v: number) => number,
    x0: number,
    x1: number,
    y1: number,
  ): void {
    const ctx = this.ctx;
    ctx.lineWidth = 1 / this.dpr;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
    ctx.beginPath();
    ctx.moveTo(x0, snap(y1));
    ctx.lineTo(x1, snap(y1));
    ctx.stroke();
  }
}
