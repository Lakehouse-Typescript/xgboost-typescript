/** Weights and gains of nodes. */

const f32 = Math.fround;

/** Regularized weight and gain formulas in double precision. */
export class GainMath {
  readonly lambda: number;
  readonly alpha: number;
  readonly maxDelta: number;
  readonly minChildWeight: number;

  constructor(lambda: number, alpha: number, maxDelta: number, minChildWeight: number) {
    this.lambda = lambda;
    this.alpha = alpha;
    this.maxDelta = maxDelta;
    this.minChildWeight = minChildWeight;
  }

  shrink(g: number): number {
    if (g > this.alpha) return g - this.alpha;
    if (g < -this.alpha) return g + this.alpha;
    return 0;
  }

  /** Unrounded optimal weight. */
  weight(g: number, h: number): number {
    if (h <= 0) return 0;
    const w = -this.shrink(g) / (h + this.lambda);
    const m = this.maxDelta;
    if (m !== 0 && (w > m || w < -m)) return w > 0 ? m : -m;
    return w;
  }

  /** Gain of a node whose weight is a single precision value. */
  gainGivenWeight(g: number, h: number, w: number): number {
    return -(2 * g * w + (h + this.lambda) * f32(w * w) + 2 * this.alpha * Math.abs(w));
  }

  gain(g: number, h: number): number {
    if (h <= 0) return 0;
    if (this.maxDelta === 0) {
      if (this.alpha === 0) return (g * g) / (h + this.lambda);
      const s = this.shrink(g);
      return (s * s) / (h + this.lambda);
    }
    const w = this.weight(g, h);
    return -(2 * g * w + (h + this.lambda) * (w * w) + 2 * this.alpha * Math.abs(w));
  }
}

/** Drops gains that are within rounding error of the parent score. `eps` belongs to the score type. */
export function thresholdLossChange(loss: number, parentGain: number, eps: number): number {
  return loss < 0 || loss > eps * Math.abs(parentGain) ? loss : 0;
}
