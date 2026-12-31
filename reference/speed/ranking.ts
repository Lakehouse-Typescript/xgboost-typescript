/**
 * Repeated ranking evaluation with fixed predictions and no trees.
 * Usage: node reference/speed/ranking.ts
 */
import { DMatrix, train, type MetricName } from '../../src/index.ts';

function measure(metric: MetricName, groups: number, size: number): void {
  let seed = 5;
  const random = (): number => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const n = groups * size;
  const levels = metric === 'auc' || metric.startsWith('ndcg') ? 5 : 2;
  const data = new DMatrix({ data: new Float32Array(n), shape: [n, 1] }, {
    label: Float32Array.from({ length: n }, () => Math.floor(random() * levels)),
    baseMargin: Float32Array.from({ length: n }, () => Math.round(random() * 32) / 16 - 1),
    group: new Uint32Array(groups).fill(size),
  });
  const { booster } = train({ objective: 'rank:ndcg', evalMetric: metric, nthread: 1 }, data, { numBoostRound: 0 });
  const score = booster.evaluate(data)[metric];
  const times: number[] = [];
  for (let i = 0; i < 12; ++i) {
    const start = performance.now();
    const value = booster.evaluate(data)[metric];
    const elapsed = performance.now() - start;
    if (value !== score) {
      throw new Error(`${metric} changed from ${score} to ${value}`);
    }
    if (i >= 3) {
      times.push(elapsed);
    }
  }
  times.sort((a, b) => a - b);
  console.log(`${groups} x ${size} rows, ${metric}: median ${times[4]!.toFixed(3)} ms, score ${score}`);
}

for (const size of [50, 1000]) {
  for (const metric of ['auc', 'ndcg@10', 'map@10', 'pre@10'] as const) {
    measure(metric, 100_000 / size, size);
  }
}
measure('auc', 1, 10_000);
