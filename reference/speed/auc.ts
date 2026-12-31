/** Repeated classification evaluation with fixed base margins and no trees. */
import { DMatrix, train, type MetricName, type Params } from '../../src/index.ts';

function measure(data: DMatrix, params: Params, evalMetric: MetricName[]): void {
  const { booster } = train({ ...params, evalMetric, nthread: 1 }, data, { numBoostRound: 0 });
  const expected = booster.evaluate(data);
  const times: number[] = [];
  for (let i = 0; i < 12; ++i) {
    const start = performance.now();
    const scores = booster.evaluate(data);
    const elapsed = performance.now() - start;
    for (const name of evalMetric) {
      if (scores[name] !== expected[name]) {
        throw new Error(`${name} changed from ${expected[name]} to ${scores[name]}`);
      }
    }
    if (i >= 3) {
      times.push(elapsed);
    }
  }
  times.sort((a, b) => a - b);
  console.log(`${data.numRows} rows, ${params.objective}, ${evalMetric.join('+')}: median ${times[4]!.toFixed(3)} ms`, expected);
}

function sample(n: number, classes: number): DMatrix {
  let seed = 5;
  const random = (): number => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const outputs = classes === 2 ? 1 : classes;
  return new DMatrix({ data: new Float32Array(n), shape: [n, 1] }, {
    label: Float32Array.from({ length: n }, () => Math.floor(random() * classes)),
    baseMargin: { data: Float32Array.from({ length: n * outputs }, () => random() * 6 - 3), shape: [n, outputs] },
    weight: classes === 2 ? undefined : Float32Array.from({ length: n }, () => random() + 0.1),
  });
}

const binary = { objective: 'binary:logistic' } as const;
const data = sample(100_000, 2);
measure(data, binary, ['auc']);
measure(data, binary, ['aucpr']);
measure(data, binary, ['auc', 'aucpr']);
measure(sample(100_000, 4), { objective: 'multi:softprob', numClass: 4 }, ['auc', 'aucpr']);
measure(sample(1_000_000, 2), binary, ['auc', 'aucpr']);
