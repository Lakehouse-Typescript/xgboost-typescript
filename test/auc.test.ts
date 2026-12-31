import assert from 'node:assert/strict';
import { test } from 'node:test';
import { DMatrix, train, type Params } from '../src/index.ts';
import { datasetOf } from '../src/api/dmatrix.ts';
import { createMetric } from '../src/metric/registry.ts';
import { matrix, numbers } from './support/data.ts';

const label = [1, 1, 1, 0, 0, 0, 1, 0, 1];
const weight = [1.3, 0, 3.2, 0.9, 1, 0.5, 2.5, 1.1, 0.2];
const baseMargin = [3, -1, 0, -0, 3, 1, 1, 2, -1];
const rows = label.map((_, i) => [i]);

/** Scores from XGBoost 3.5.0 with the same base margins and no trees. */
function check(data: DMatrix, params: Params, auc: number, aucpr: number): void {
  const score = (evalMetric: Params['evalMetric']) =>
    train({ ...params, evalMetric }, data, { numBoostRound: 0 }).booster.evaluate(data);
  assert.deepEqual(score(['auc', 'aucpr']), { auc, aucpr });
  assert.deepEqual(score(['aucpr', 'auc']), { aucpr, auc });
  assert.deepEqual(score('auc'), { auc });
  assert.deepEqual(score('aucpr'), { aucpr });
}

test('ROC and PR handle tied scores, fractional labels and zero weights', () => {
  const data = new DMatrix(rows, { label, weight, baseMargin });
  check(data, {}, 0.3259920546529581, 0.5805023170705277);
  check(data.set({ label: [0.3, ...label.slice(1)] }), {}, 0.20413390476603183, 0.4232918444424698);
  check(data.set({ label: label.map(() => 1) }), {}, NaN, NaN);
  check(data.set({ label, weight: weight.map(() => 0) }), { baseScore: 0.5 }, NaN, NaN);
});

test('binary probabilities preserve both zeros, subnormals and adjacent float values', () => {
  const n = 1201;
  const levels = [0, -0, 2 ** -149, 2 ** -148, 0.5, 0.5 + 2 ** -24, 1 - 2 ** -24, 1];
  const y = Float32Array.from({ length: n }, (_, i) => Number((i * 19) % 31 < 12));
  const p = Float32Array.from(y, (_, i) => levels[i % levels.length]!);
  const data = new DMatrix({ data: new Float32Array(n), shape: [n, 1] }, { label: y, baseMargin: p });
  check(data, {}, 0.5044559373539037, 0.3914427327057992);
  // A single out-of-range score or fractional label requires the general path.
  p[n - 1] = -0.75;
  check(data.set({ baseMargin: p }), {}, 0.5046239481065918, 0.3914865036830702);
  p[n - 1] = 1.25;
  check(data.set({ baseMargin: p }), {}, 0.503265252454418, 0.38908568303613106);
  p[n - 1] = 0.5;
  y[n - 1] = 0.25;
  check(data.set({ baseMargin: p, label: y }), {}, 0.503918258481998, 0.3913902724885631);
});

test('unweighted scores match explicit unit weights on sliced inputs across sort thresholds', () => {
  const next = numbers(117);
  for (const n of [127, 128, 1199, 1200]) {
    const y = Float32Array.from({ length: n }, () => Number(next() < 0.3));
    const data = new DMatrix({ data: new Float32Array(n), shape: [n, 1] }, { label: y });
    const plain = datasetOf(data);
    const weighted = datasetOf(data.set({ weight: new Float32Array(n).fill(1) }));
    const scores = Float32Array.from({ length: n + 2 }, next).subarray(1, n + 1);
    for (const last of [0.5, NaN, Infinity, -Infinity]) {
      scores[n - 1] = last;
      const before = scores.slice();
      for (const name of ['auc', 'aucpr']) {
        const metric = createMetric(name);
        assert.equal(metric.evaluate(scores, plain), metric.evaluate(scores, weighted));
      }
      assert.deepEqual(scores, before);
    }
  }
});

test('only multiclass ROC weights each output by class prevalence', () => {
  const data = new DMatrix(rows, {
    label: [0, 2, 1, 0, 1, 0, 0, 2, 0],
    weight,
    baseMargin: baseMargin.map((v) => [v, Math.abs(v % 2), -v]),
  });
  const params = { objective: 'multi:softprob', numClass: 3 } as const;
  check(data, params, 0.485628662228191, 0.3145648463626954);
  check(data.set({ label }), params, NaN, NaN);
  const twoColumns = (a: number[]): number[][] => a.map((v, i) => [v, a[a.length - i - 1]!]);
  const multi = new DMatrix(rows, { label: twoColumns(label), weight, baseMargin: twoColumns(baseMargin) });
  check(multi, { numTarget: 2 }, 0.26452715270696003, 0.6017387255765686);
});

test('ranking keeps its pairwise ROC and skips groups without both classes for PR', () => {
  const data = new DMatrix(rows, { label, baseMargin, group: [2, 4, 3], weight: [0.25, 1.3, 2.4] });
  check(data, { objective: 'rank:map' }, 0.29166666666666663, 0.30206013269298626);
});

test('paired scores follow each evaluation set and round in the requested metric order', () => {
  const training = matrix('label', 1600, 7);
  const valid = matrix('label', 1201, 5);
  const run = (evalMetric: Params['evalMetric']) => train({ objective: 'binary:logistic', evalMetric }, training, {
    evals: { training, valid }, numBoostRound: 10, earlyStoppingRounds: 3,
  });
  const paired = run(['aucpr', 'logloss', 'auc']);
  const roc = run('auc');
  const pr = train({ objective: 'binary:logistic', evalMetric: 'aucpr' }, training, {
    evals: { training, valid }, numBoostRound: roc.history.valid.auc!.length,
  });
  assert.deepEqual(Object.keys(paired.history.valid), ['aucpr', 'logloss', 'auc']);
  assert.equal(paired.bestIteration, roc.bestIteration);
  assert.equal(paired.bestScore, roc.bestScore);
  for (const key of ['training', 'valid'] as const) {
    assert.deepEqual(paired.history[key].auc, roc.history[key].auc);
    assert.deepEqual(paired.history[key].aucpr, pr.history[key].aucpr);
  }
});
