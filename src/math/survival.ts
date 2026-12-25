/** Accelerated failure time loss for censored labels. */
import { exp, log } from './double.ts';
import { once } from './float.ts';
import { erf } from './special.ts';

export type AftDistribution = 'normal' | 'logistic' | 'extreme';

interface Distribution {
  pdf(z: number): number;
  cdf(z: number): number;
  gradPdf(z: number): number;
  hessPdf(z: number): number;
  /** Gradient and hessian when the prediction is infinitely far from the label. */
  limitGrad(censoring: Censoring, positive: boolean, sigma: number): number;
  limitHess(censoring: Censoring, positive: boolean, sigma: number): number;
}
type Censoring = 'none' | 'right' | 'left' | 'interval';

const MIN_GRADIENT = -15;
const MAX_GRADIENT = 15;
const MIN_HESSIAN = 1e-16;
const MAX_HESSIAN = 15;
const EPS = 1e-12;
const SQRT_2PI = Math.sqrt(2 * Math.PI);
const SQRT2 = Math.sqrt(2);

function limit(censoring: Censoring, positive: boolean, low: number, high: number): number {
  if (censoring === 'right') return positive ? low : 0;
  if (censoring === 'left') return positive ? 0 : high;
  return positive ? low : high;
}

const normal: Distribution = {
  pdf: (z) => exp((-z * z) / 2) / SQRT_2PI,
  cdf: (z) => 0.5 * (1 + erf(z / SQRT2)),
  gradPdf: (z) => -z * normal.pdf(z),
  hessPdf: (z) => (z * z - 1) * normal.pdf(z),
  limitGrad: (c, positive) => limit(c, positive, MIN_GRADIENT, MAX_GRADIENT),
  limitHess(c, positive, sigma) {
    const inner = 1 / (sigma * sigma);
    if (c === 'right') return positive ? inner : MIN_HESSIAN;
    if (c === 'left') return positive ? MIN_HESSIAN : inner;
    return inner;
  },
};

const logistic: Distribution = {
  pdf(z) {
    const w = exp(z);
    if (w === Infinity || w * w === Infinity) return 0;
    return w / ((1 + w) * (1 + w));
  },
  cdf(z) {
    const w = exp(z);
    return w === Infinity ? 1 : w / (1 + w);
  },
  gradPdf(z) {
    const w = exp(z);
    return w === Infinity ? 0 : (logistic.pdf(z) * (1 - w)) / (1 + w);
  },
  hessPdf(z) {
    const w = exp(z);
    if (w === Infinity || w * w === Infinity) return 0;
    return (logistic.pdf(z) * (w * w - 4 * w + 1)) / ((1 + w) * (1 + w));
  },
  limitGrad: (c, positive, sigma) => limit(c, positive, -1 / sigma, 1 / sigma),
  limitHess: () => MIN_HESSIAN,
};

const extreme: Distribution = {
  pdf(z) {
    const w = exp(z);
    return w === Infinity ? 0 : w * exp(-w);
  },
  cdf: (z) => 1 - exp(-exp(z)),
  gradPdf(z) {
    const w = exp(z);
    return w === Infinity ? 0 : (1 - w) * extreme.pdf(z);
  },
  hessPdf(z) {
    const w = exp(z);
    if (w === Infinity || w * w === Infinity) return 0;
    return (w * w - 3 * w + 1) * extreme.pdf(z);
  },
  limitGrad: (c, positive, sigma) => limit(c, positive, MIN_GRADIENT, 1 / sigma),
  limitHess: (c, positive) => (c !== 'left' && positive ? MAX_HESSIAN : MIN_HESSIAN),
};

const DISTRIBUTIONS: Record<AftDistribution, Distribution> = { normal, logistic, extreme };

function clip(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/** Label interval of every row, also on the logarithmic scale. */
export interface LabelBounds {
  readonly lower: Float32Array;
  readonly upper: Float32Array;
  readonly logLower: Float64Array;
  readonly logUpper: Float64Array;
}

export const logOfBounds: (bounds: Float32Array) => Float64Array = once((bounds) => Float64Array.from(bounds, log));

/** Negative log likelihood of a label interval given the predicted log time. */
export function aftLoss(name: AftDistribution, { lower, upper, logLower, logUpper }: LabelBounds, i: number, pred: number, sigma: number): number {
  const d = DISTRIBUTIONS[name];
  const from = lower[i]!;
  const to = upper[i]!;
  if (from === to) return -log(fmax(d.pdf((logLower[i]! - pred) / sigma) / (sigma * from), EPS));
  const hi = to === Infinity ? 1 : d.cdf((logUpper[i]! - pred) / sigma);
  const lo = from <= 0 ? 0 : d.cdf((logLower[i]! - pred) / sigma);
  return -log(fmax(hi - lo, EPS));
}

function fmax(a: number, b: number): number {
  return a !== a ? b : Math.max(a, b);
}

/** Writes gradient and hessian of the loss with respect to the predicted log time. */
export function aftGradient(name: AftDistribution, { lower, upper, logLower, logUpper }: LabelBounds, i: number, pred: number, sigma: number, out: Float64Array): void {
  const d = DISTRIBUTIONS[name];
  const from = lower[i]!;
  const to = upper[i]!;
  let censoring: Censoring;
  let positive: boolean;
  let gn: number;
  let gd: number;
  let hn: number;
  let hd: number;
  if (from === to) {
    const z = (logLower[i]! - pred) / sigma;
    const pdf = d.pdf(z);
    const g = d.gradPdf(z);
    censoring = 'none';
    positive = z > 0;
    gn = g;
    gd = sigma * pdf;
    hn = -(pdf * d.hessPdf(z) - g * g);
    hd = sigma * sigma * pdf * pdf;
  } else {
    let zu = 0;
    let zl = 0;
    let pdfU = 0;
    let cdfU = 1;
    let gradU = 0;
    let pdfL = 0;
    let cdfL = 0;
    let gradL = 0;
    censoring = 'interval';
    if (to === Infinity) censoring = 'right';
    else {
      zu = (logUpper[i]! - pred) / sigma;
      pdfU = d.pdf(zu);
      cdfU = d.cdf(zu);
      gradU = d.gradPdf(zu);
    }
    if (from <= 0) censoring = 'left';
    else {
      zl = (logLower[i]! - pred) / sigma;
      pdfL = d.pdf(zl);
      cdfL = d.cdf(zl);
      gradL = d.gradPdf(zl);
    }
    positive = zu > 0 || zl > 0;
    const cdf = cdfU - cdfL;
    const pdf = pdfU - pdfL;
    gn = pdf;
    gd = sigma * cdf;
    hn = -(cdf * (gradU - gradL) - pdf * pdf);
    hd = gd * gd;
  }
  let g = gn / gd;
  if (gd < EPS && !Number.isFinite(g)) g = d.limitGrad(censoring, positive, sigma);
  let h = hn / hd;
  if (hd < EPS && !Number.isFinite(h)) h = d.limitHess(censoring, positive, sigma);
  out[0] = clip(g, MIN_GRADIENT, MAX_GRADIENT);
  out[1] = clip(h, MIN_HESSIAN, MAX_HESSIAN);
}
