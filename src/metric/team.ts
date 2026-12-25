/** Losses added up on several threads. */
import { ROW_CELLS } from '../data/dataset.ts';
import type { JsonObject } from '../io/json.ts';
import { allShared, sharedFloat64 } from '../threads/memory.ts';
import { limits, parallel, reliably, threads, type Kind } from '../threads/pool.ts';
import { BLOCK, sumAlone, type LossMetric, type Sum } from './metric.ts';
import { createMetric } from './registry.ts';

interface Raw {
  readonly source: string;
  readonly config: JsonObject;
  readonly input: object;
  readonly n: number;
  /** Blocks of a unit. */
  readonly size: number;
  /** Loss and weight of each block. */
  readonly totals: Float64Array;
}

export const LOSSES: Kind<Raw, { raw: Raw; metric: LossMetric<object> }> = {
  id: 9,
  attach(raw) {
    const metric = createMetric(raw.source) as unknown as LossMetric<object>;
    metric.loadConfig(raw.config);
    return { raw, metric };
  },
  run({ raw: { input, n, size, totals }, metric }, _op, unit) {
    for (let b = unit * size, end = Math.min(b + size, totals.length / 2); b < end; ++b) {
      const { residue, weight } = metric.block(input, b, n);
      totals[2 * b] = residue;
      totals[2 * b + 1] = weight;
    }
  },
};

export const sumTogether: Sum = (metric, input, n) =>
  reliably(() => {
    const together = threads(n * ROW_CELLS);
    if (together === 1) return sumAlone(metric, input, n);
    const blocks = Math.ceil(n / BLOCK);
    const raw: Raw = {
      source: metric.source,
      config: metric.saveConfig(),
      input: allShared(input),
      n,
      size: Math.max(1, Math.round(limits.rows / BLOCK)),
      totals: sharedFloat64(2 * blocks),
    };
    parallel(LOSSES, raw, 0, Math.ceil(blocks / raw.size), together);
    const total = { residue: 0, weight: 0 };
    for (let b = 0; b < blocks; ++b) {
      total.residue += raw.totals[2 * b]!;
      total.weight += raw.totals[2 * b + 1]!;
    }
    return total;
  });
