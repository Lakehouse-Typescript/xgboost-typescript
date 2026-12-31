import assert from 'node:assert/strict';
import { test } from 'node:test';
import { DMatrix, train } from '../src/index.ts';
import { datasetOf } from '../src/api/dmatrix.ts';
import { createMetric } from '../src/metric/registry.ts';
import { failure, numbers } from './support/data.ts';

/** Reference calculation in descending label order, including pairs with equal labels. */
function pairwise(labels: Float32Array, scores: Float32Array, weight: number): number {
  const rows = Array.from(labels.keys()).sort((i, j) => labels[j]! - labels[i]!);
  const w = Math.fround(weight * weight);
  let total = 0;
  let area = 0;
  for (let i = 0; i < rows.length; ++i) {
    for (let j = i + 1; j < rows.length; ++j) {
      const d = Math.fround(scores[rows[i]!]! - scores[rows[j]!]!);
      const credit = d === 0 ? 0.5 : Number(d > 0);
      area += Math.fround(credit * w);
      total += w;
    }
  }
  return total === 0 ? area : area / total;
}

test('ranking AUC matches pairwise scoring across group sizes, weights and ties', () => {
  const next = numbers(31);
  const metric = createMetric('auc');
  for (const n of [3, 23, 24, 25, 63, 64, 65, 257, 1201]) {
    const label = Float32Array.from({ length: n }, () => Math.floor(next() * 4));
    const data = new DMatrix({ data: new Float32Array(n), shape: [n, 1] }, { label, group: [n] });
    const scores = Float32Array.from(label, () => Math.floor(next() * 9));
    const special = Float32Array.of(NaN, -0, 0, Infinity, Infinity, -Infinity, -Infinity, 2 ** -149);
    for (const w of [0, 1, 1.3, 1e-22, 1e23]) {
      const weight = Math.fround(w);
      const d = datasetOf(data.set({ weight: [weight] }));
      const mixed = scores.slice();
      mixed.set(special.subarray(0, n));
      for (const p of [scores, mixed, new Float32Array(n)]) {
        const before = p.slice();
        assert.equal(metric.evaluate(p, d), pairwise(label, p, weight));
        assert.deepEqual(p, before);
      }
    }
  }
});

const rows = Array.from({ length: 55 }, (_, i) => i);

function queries(label: number[]): DMatrix {
  return new DMatrix(rows.map((i) => [i]), {
    label,
    group: [4, 41, 7, 3],
    weight: [0.25, 1.3, 1, 1],
    baseMargin: rows.map((i) => (i * 17) % 7),
  });
}

test('ranking metrics match XGBoost 3.5.0 with ties at the cutoff and unequal group sizes', () => {
  const data = queries(rows.map((i) => Number((i * 7) % 13 < 5)));
  const { booster } = train({
    objective: 'rank:ndcg',
    evalMetric: ['auc', 'ndcg@3', 'ndcg@32', 'ndcg@33', 'ndcg', 'map@3', 'pre@3', 'map@32-', 'pre@32', 'map@33', 'map'],
  }, data, { numBoostRound: 0 });
  // Scores from Python with the same base margins and no trees.
  const expected = {
    auc: 0.4346689895470383,
    'ndcg@3': 0.23851076427653942,
    'ndcg@32': 0.5887536293230429,
    'ndcg@33': 0.6005420884722624,
    ndcg: 0.6231581689521186,
    'map@3': 0.1995305191120253,
    'pre@3': 0.21126760847155623,
    'map@32-': 0.4092301054119722,
    'pre@32': 0.45225519847173273,
    'map@33': 0.4189398789805226,
    map: 0.43736401989146645,
  };
  assert.deepEqual(booster.evaluate(data), expected);
  assert.deepEqual(booster.evaluate(data), expected);
  assert.deepEqual(booster.reset().evaluate(data), expected);
});

test('ranking caches follow changes to gains, labels and group boundaries', () => {
  const label = rows.map((i) => (i * 13) % 32);
  const data = queries(label);
  const { booster } = train({ objective: 'rank:ndcg', evalMetric: ['auc', 'ndcg@3'] }, data, { numBoostRound: 0 });
  const expected = { auc: 0.6359901277584205, 'ndcg@3': 0.21727266911982515 };
  assert.deepEqual(booster.evaluate(data), expected);
  booster.setParams({ ndcgExpGain: false });
  const linear = { ...expected, 'ndcg@3': 0.7379574404176811 };
  assert.deepEqual(booster.evaluate(data), linear);
  assert.deepEqual(booster.evaluate(data.set({ label: label.map((y) => y / 4) })), linear);
  booster.setParams({ ndcgExpGain: true });
  assert.throws(() => booster.evaluate(data), failure('ERR_INVALID_DATA', /integer/));
  data.set({ label });
  assert.deepEqual(booster.evaluate(data), expected);
  const other = queries(label).set({ group: [14, 21, 17, 3] });
  const regrouped = booster.evaluate(other);
  assert.notDeepEqual(regrouped, expected);
  assert.deepEqual(booster.evaluate(data.set({ group: other.group })), regrouped);
  data.set({ label: label.map((y) => 31 - y) });
  assert.deepEqual(booster.evaluate(data), booster.copy().evaluate(data));
  assert.notEqual(booster.evaluate(data).auc, regrouped.auc);
});

test('top-k keeps input order for tied scores and counts MAP hits beyond the cutoff', () => {
  const data = new DMatrix([[0], [1], [2], [3], [4], [5]], {
    group: [6], label: [1, 0, 1, 0, 0, 0], baseMargin: [1, 1, 1, 0, 0, 0],
  });
  const { booster } = train({ objective: 'rank:map', evalMetric: ['map@2', 'pre@2'] }, data, { numBoostRound: 0 });
  assert.deepEqual(booster.evaluate(data), { 'map@2': 0.5, 'pre@2': 0.5 });
  data.set({ label: [1, 0, 0, 0, 0, 0] });
  assert.deepEqual(booster.evaluate(data), { 'map@2': 1, 'pre@2': 0.5 });
  data.set({ label: [1, 0, 0, 0, 0, 2 ** -21] });
  assert.equal(booster.evaluate(data)['map@2'], 1 / (1 + 2 ** -21));
});
