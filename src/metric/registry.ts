/** Lookup of evaluation metrics by name. */
import type { Dataset } from '../data/dataset.ts';
import { invalidParam } from '../errors.ts';
import { round17 } from '../math/format.ts';
import { AreaUnderCurve, type CurveScores } from './auc.ts';
import {
  LossMetric,
  MulticlassMetric,
  NormalNloglik,
  error,
  gammaDeviance,
  gammaNloglik,
  logloss,
  mae,
  mape,
  poissonNloglik,
  rmse,
  rmsle,
  tweedieNloglik,
  type Metric,
  type Sum,
} from './metric.ts';
import { AftNloglik, AlphaMetric, IntervalAccuracy, PseudoHuberMetric } from './parametric.ts';
import { CoxNloglik, MedianSignificance, RankMetric } from './rank.ts';

const FACTORIES = {
  rmse,
  rmsle,
  mae,
  mape,
  mphe: () => new PseudoHuberMetric(),
  logloss,
  error,
  merror: () => new MulticlassMetric('merror'),
  mlogloss: () => new MulticlassMetric('mlogloss'),
  auc: () => new AreaUnderCurve('auc'),
  aucpr: () => new AreaUnderCurve('aucpr'),
  pre: (p) => new RankMetric('pre', p),
  ndcg: (p) => new RankMetric('ndcg', p),
  map: (p) => new RankMetric('map', p),
  ams: (p) => new MedianSignificance(p),
  quantile: () => new AlphaMetric('quantile'),
  expectile: () => new AlphaMetric('expectile'),
  'poisson-nloglik': poissonNloglik,
  'gamma-nloglik': gammaNloglik,
  'gamma-deviance': gammaDeviance,
  'tweedie-nloglik': tweedieNloglik,
  'normal-nloglik': () => new NormalNloglik(),
  'cox-nloglik': () => new CoxNloglik(),
  'aft-nloglik': () => new AftNloglik(),
  'interval-regression-accuracy': () => new IntervalAccuracy(),
} satisfies Record<string, (param: string | null) => Metric>;

type BaseName = keyof typeof FACTORIES;
export type { BaseName as MetricBaseName };
/** Name of a built-in metric, optionally with a parameter such as `ndcg@10`, `error@0.7` or `map@5-`. */
export type MetricName =
  | Exclude<BaseName, 'ams' | 'tweedie-nloglik'>
  | `${'error' | 'ams' | 'tweedie-nloglik'}@${number}`
  | `${'pre' | 'ndcg' | 'map'}${`@${number}` | ''}${'-' | ''}`;

const METRICS = Object.keys(FACTORIES) as BaseName[];

const MAXIMIZED: readonly string[] = ['auc', 'aucpr', 'pre', 'map', 'ndcg', 'ams', 'interval-regression-accuracy'] satisfies BaseName[];

/** Direction of a built-in metric, `null` for any other name. */
export function largerIsBetter(name: string): boolean | null {
  const base = name.replace(/(@.*|-)$/, '');
  return Object.hasOwn(FACTORIES, base) ? MAXIMIZED.includes(base) : null;
}

export function createMetric(name: string): Metric {
  const at = name.indexOf('@');
  let prefix = name;
  let param: string | null = null;
  if (at >= 0) {
    prefix = name.slice(0, at);
    param = name.slice(at + 1);
  } else if (name.endsWith('-')) {
    prefix = name.slice(0, -1);
    param = '-';
  }
  if (!Object.hasOwn(FACTORIES, prefix)) {
    throw invalidParam(`Unknown metric "${name}". Available: ${METRICS.join(', ')}.`);
  }
  const metric: Metric = FACTORIES[prefix as BaseName](param);
  if (metric instanceof LossMetric) metric.source = name;
  return metric;
}

/** Result of one metric on one data set. */
export interface MetricResult {
  readonly metric: string;
  readonly value: number;
}

/** Keep metric order for early stopping. Only classification shares the two curves' sort. */
export function evaluateMetrics(metrics: readonly Metric[], preds: Float32Array, data: Dataset, sum: Sum): MetricResult[] {
  const paired = !data.groupPtr?.length && metrics.length > 1
    && metrics.some((m) => m.name === 'auc') && metrics.some((m) => m.name === 'aucpr');
  let areas: CurveScores | undefined;
  return metrics.map((m) => {
    if (paired && m instanceof AreaUnderCurve) {
      areas ??= m.classification(preds, data, 'both');
      return { metric: m.name, value: round17(areas[m.name]) };
    }
    return { metric: m.name, value: round17(m.evaluate(preds, data, sum)) };
  });
}
