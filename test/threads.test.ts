/** Several threads have to give the bits of one thread, and work has to go on where threads fail. */
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdtempSync, readFileSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { before, after, describe, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { Booster, cv, DMatrix, setWarningHandler, train, trainAsync, type CustomObjective, type MetricName, type Params } from '../src/index.ts';
import { allocate } from '../src/booster/rows.ts';
import { addTree, ANSWERS } from '../src/booster/team.ts';
import { Dataset } from '../src/data/dataset.ts';
import { divide } from '../src/data/matrix.ts';
import { unsupported } from '../src/errors.ts';
import { clear, Interrupted, Kept, scoped, share, shareKernel, toShared } from '../src/threads/memory.ts';
import { limits, parallel, reliably, threads, withThreads, type Kind } from '../src/threads/pool.ts';
import { RegTree } from '../src/tree/regtree.ts';
import { addParts, addRows, markParts, splitRows } from '../src/tree/sparse.ts';
import { TreeTeam } from '../src/tree/team.ts';
import { compareApi } from './support/api.ts';
import { compareBatches } from './support/batches.ts';
import { compareCore } from './support/core.ts';
import { failure, numbers } from './support/data.ts';
import { countTogether, recorded } from './support/fixtures.ts';
import { compareUpdates } from './support/updates.ts';

setWarningHandler(null);

const usual = { ...limits };
/** Lets the smallest loops use all threads. */
const smallest = { kernel: 1, threads: 0, loop: 1, rows: 16, prepare: 0, most: 5 };
before(() => void Object.assign(limits, smallest));
after(() => void Object.assign(limits, usual));

describe('three threads repeat the runs recorded from XGBoost', () => {
  for (const name of ['core', 'large', 'wide', 'diverged', 'evicted']) {
    test(name, async () => {
      const together = await countTogether(() => {
        for (const c of recorded(name, 3)) assert.deepEqual(compareCore(c).differences, [], c.id);
      });
      assert.ok(together > 0);
    });
  }
  test('batches', async () => {
    const together = await countTogether(async () => {
      for (const c of recorded('batches', 3)) assert.deepEqual((await compareBatches(c)).differences, [], c.id);
    });
    assert.ok(together > 0);
  });
  test('api', async () => {
    const together = await countTogether(() => {
      for (const c of recorded('api', 3)) assert.deepEqual(compareApi(c), [], c.id);
    });
    assert.ok(together > 0);
  });
  test('updates', async () => {
    const together = await countTogether(() => {
      for (const c of recorded('updates', 3)) assert.deepEqual(compareUpdates(c).differences, [], c.id);
    });
    assert.ok(together > 0);
  });
});

function problem(rows: number, cols: number, missing: number, outputs = 1): { x: Float32Array; y: number[][]; w: number[] } {
  const next = numbers(rows + cols);
  const x = Float32Array.from({ length: rows * cols }, () => (next() < missing ? NaN : Math.fround(next() * 2 - 1)));
  const y = Array.from({ length: rows }, (_, i) =>
    Array.from({ length: outputs }, (_, k) => ((x[i * cols + k]! || 0) - (x[i * cols + 1]! || 0) * (x[i * cols + 2]! || 0) + next() / 5 > 0 ? 1 : 0)),
  );
  return { x, y, w: Array.from({ length: rows }, () => 0.5 + next()) };
}

const digest = (a: Uint8Array | Float32Array): string =>
  createHash('sha256').update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)).digest('hex');

describe('the number of threads does not matter', () => {
  const cases: [string, Params, { missing?: number; outputs?: number; rounds?: number }?][] = [
    ['for binary labels', { objective: 'binary:logistic' }],
    ['with missing values', { objective: 'binary:logistic' }, { missing: 0.2 }],
    ['with bins of two bytes', { maxBin: 900 }],
    ['with sampled rows and columns', { subsample: 0.6, colsampleBytree: 0.7, colsampleBylevel: 0.8, colsampleBynode: 0.7, seed: 3 }, { missing: 0.1 }],
    ['with new bins in every round', { treeMethod: 'approx', objective: 'binary:logistic' }, { missing: 0.1 }],
    ['with exact splits', { treeMethod: 'exact', maxDepth: 4 }],
    ['with exact splits of some rows and columns', { treeMethod: 'exact', subsample: 0.6, colsampleBylevel: 0.6, monotoneConstraints: [1, -1] }, { missing: 0.2 }],
    ['with exact splits and several trees per round', { treeMethod: 'exact', maxDepth: 4, numParallelTree: 3, subsample: 0.6 }, { missing: 0.1 }],
    ['with exact splits in deep trees', { treeMethod: 'exact', maxDepth: 12, minChildWeight: 0, interactionConstraints: [[0, 1, 2], [2, 3, 4, 5]] }],
    ['with several trees per round', { numParallelTree: 3, subsample: 0.5, learningRate: 1 }],
    ['with one tree per output', {}, { outputs: 3 }],
    ['with vector leaves', { multiStrategy: 'multi_output_tree' }, { outputs: 3, missing: 0.1 }],
    ['with many leaves', { growPolicy: 'lossguide', maxLeaves: 200, maxDepth: 0, minChildWeight: 0 }],
    ['with deep trees', { maxDepth: 14, minChildWeight: 0, regLambda: 0 }],
    ['with few kept histograms', { maxDepth: 8, maxCachedHistNode: 8 }],
    ['with monotone constraints', { monotoneConstraints: [1, -1, 0, 1], maxDepth: 5 }],
    ['with monotone constraints and vector leaves', { monotoneConstraints: [1, -1], multiStrategy: 'multi_output_tree' }, { outputs: 2 }],
    ['with interaction constraints', { interactionConstraints: [[0, 1], [2, 3, 4], [1, 5]] }],
    ['with regularization', { regAlpha: 0.3, maxDeltaStep: 0.4, gamma: 0.1 }],
    ['with dropout', { booster: 'dart', rateDrop: 0.4 }, { rounds: 8 }],
    ['with a linear model', { booster: 'gblinear', updater: 'coord_descent' }],
  ];
  for (const [name, params, { missing = 0, outputs = 1, rounds = 4 } = {}] of cases) {
    test(name, () => {
      const cols = 9;
      const { x, y, w } = problem(5000, cols, missing, outputs);
      const run = (nthread: number): Record<string, string> => {
        // The first pieces of memory come back at once.
        clear();
        const matrix = (from: number, to: number): DMatrix =>
          new DMatrix({ data: x.slice(from * cols, to * cols), shape: [to - from, cols] }, { label: y.slice(from, to), weight: w.slice(from, to) });
        const { booster, history } = train({ ...params, nthread }, matrix(0, 4000), { numBoostRound: rounds, evals: { valid: matrix(4000, 5000) } });
        const all = matrix(0, 5000);
        const few = matrix(0, 60);
        booster.attributes.set('history', JSON.stringify(history));
        const out: Record<string, string> = {
          model: digest(booster.save()),
          value: digest(booster.predict(all)),
          contributions: digest(booster.predictContributions(few)),
          interactions: digest(booster.predictInteractions(few)),
        };
        if (booster.type !== 'gblinear') {
          out.leaf = digest(booster.predictLeaf(all));
          if (params.multiStrategy === undefined) out.approximate = digest(booster.predictContributions(all, { approximate: true }));
        }
        return out;
      };
      const one = run(1);
      assert.deepEqual(run(2), one);
      assert.deepEqual(run(5), one);
    });
  }

  const objectives: [Params, (v: number) => number][] = [
    [{ objective: 'reg:absoluteerror' }, (v) => v],
    [{ objective: 'reg:quantileerror', quantileAlpha: [0.1, 0.5, 0.8] }, (v) => v],
    [{ objective: 'reg:expectileerror', expectileAlpha: [0.2, 0.7] }, (v) => v],
    [{ objective: 'reg:normal' }, (v) => v],
    [{ objective: 'reg:pseudohubererror', huberSlope: 0.4 }, (v) => v],
    [{ objective: 'reg:tweedie', tweedieVariancePower: 1.3 }, Math.abs],
    [{ objective: 'multi:softprob', numClass: 4 }, (v) => Math.floor(Math.abs(v)) % 4],
    [{ objective: 'survival:cox' }, (v) => v || 1],
    [{ objective: 'survival:aft', aftLossDistribution: 'extreme', aftLossDistributionScale: 0.7 }, Math.abs],
    [{ objective: 'rank:ndcg' }, (v) => Math.floor(Math.abs(v)) % 4],
    [{ objective: 'rank:map', lambdarankNumPairPerSample: 3 }, (v) => (v > 0 ? 1 : 0)],
    [{ objective: 'rank:pairwise', lambdarankPairMethod: 'mean', lambdarankNumPairPerSample: 2 }, (v) => Math.floor(Math.abs(v)) % 3],
    [{ objective: 'rank:ndcg', lambdarankUnbiased: true, lambdarankNumPairPerSample: 8 }, (v) => Math.floor(Math.abs(v)) % 4],
  ];
  for (const [params, toLabel] of objectives) {
    test(`for ${Object.values(params).slice(0, 3).join(', ')}`, () => {
      const { x, w } = problem(3000, 5, 0.1);
      const next = numbers(12);
      const label = Float32Array.from({ length: 3000 }, (_, i) => toLabel(3 * (x[5 * i]! || 0) + 2 * (x[5 * i + 1]! || 0) + next()));
      const group = Array.from({ length: 100 }, (_, i) => (i % 2 === 0 ? 10 : 50));
      const ranking = params.objective!.startsWith('rank');
      const run = (nthread: number): string => {
        const d = new DMatrix(
          { data: x, shape: [3000, 5] },
          {
            label,
            weight: ranking ? w.slice(0, 100) : w,
            ...(ranking ? { group } : {}),
            ...(params.objective === 'survival:aft' ? { labelLowerBound: label, labelUpperBound: label.map((v, i) => (i % 3 === 0 ? Infinity : v + 1)) } : {}),
          },
        );
        return digest(train({ ...params, nthread }, d, { numBoostRound: 4 }).booster.save());
      };
      assert.equal(run(3), run(1));
    });
  }

  const scored: [Params, MetricName[], (v: number) => number][] = [
    [{ objective: 'reg:squarederror' }, ['rmse', 'rmsle', 'mae', 'mape', 'mphe'], (v) => v],
    [{ objective: 'reg:squarederror', multiStrategy: 'multi_output_tree' }, ['rmse', 'mphe'], (v) => v],
    [{ objective: 'binary:logistic' }, ['logloss', 'error@0.123456789', 'auc'], (v) => Number(v > 1.5)],
    [{ objective: 'count:poisson' }, ['poisson-nloglik', 'gamma-nloglik', 'gamma-deviance', 'tweedie-nloglik@1.23456789'], (v) => v],
    [{ objective: 'multi:softmax', numClass: 3 }, ['merror', 'mlogloss'], (v) => Math.trunc(v)],
    [{ objective: 'reg:quantileerror', quantileAlpha: [0.1, 0.123456789, 0.8] }, ['quantile'], (v) => v],
    [{ objective: 'reg:expectileerror', expectileAlpha: [0.2, 0.7] }, ['expectile'], (v) => v],
    [{ objective: 'reg:normal' }, ['normal-nloglik'], (v) => v],
    [{ objective: 'survival:aft', aftLossDistribution: 'logistic', aftLossDistributionScale: 0.3 }, ['aft-nloglik', 'interval-regression-accuracy'], (v) => v],
  ];
  for (const [params, evalMetric, toLabel] of scored) {
    test(`to ${evalMetric.join(', ')}`, () => {
      const { x, w } = problem(9000, 5, 0.1);
      const cols = params.multiStrategy === undefined ? 1 : 2;
      const label = Array.from({ length: 9000 }, (_, i) => Array.from({ length: cols }, (_, k) => toLabel(1.5 + (x[5 * i + k]! || 0) + (x[5 * i + 2]! || 0) * 0.4)));
      const bounds = params.objective === 'survival:aft' ? { labelLowerBound: label.map((v) => v[0]!), labelUpperBound: label.map((v, i) => (i % 3 === 0 ? Infinity : v[0]! + 1)) } : {};
      for (const weight of [undefined, w]) {
        const d = new DMatrix({ data: x, shape: [9000, 5] }, { label, ...bounds, ...(weight && { weight }) });
        const { booster } = train({ ...params, evalMetric }, d, { numBoostRound: 2 });
        const scores = (nthread: number): object => booster.setParams({ nthread }).evaluate(d);
        assert.deepEqual(Object.keys(scores(3)).length, evalMetric.length);
        assert.deepEqual(scores(3), scores(1));
      }
    });
  }

  test('for sparse rows', () => {
    const next = numbers(31);
    const [rows, cols] = [2500, 300];
    const indptr = [0];
    const indices: number[] = [];
    const data: number[] = [];
    for (let r = 0; r < rows; ++r) {
      for (let f = 0; f < cols; ++f) if (next() < 0.03) data.push(Math.floor(next() * 20) / 4), indices.push(f);
      indptr.push(data.length);
    }
    const label = indptr.slice(1).map((e, r) => [data[e - 1]! || 0, (e - indptr[r]!) % 5]);
    const cases: Params[] = [{ maxDepth: 9, minChildWeight: 0 }, { multiStrategy: 'multi_output_tree' }, { treeMethod: 'approx', colsampleBynode: 0.5 }, { treeMethod: 'exact' }];
    for (const params of cases) {
      const run = (nthread: number): string => {
        const d = new DMatrix({ format: 'csr', indptr, indices, data, shape: [rows, cols] }, { label });
        return digest(train({ ...params, nthread }, d, { numBoostRound: 3 }).booster.save());
      };
      assert.equal(run(3), run(1), JSON.stringify(params));
    }
  });

  test('for sparse rows with many values, and for few values in dense data', () => {
    const next = numbers(5);
    const [rows, cols] = [2000, 10];
    for (const share of [0.5, 0.1]) {
      // Two columns have no values at all.
      const x = Float32Array.from({ length: rows * cols }, (_, i) => (next() < share && i % 5 < 4 ? next() : NaN));
      const label = Float32Array.from({ length: rows }, (_, r) => (x[r * cols]! || 0) + (x[r * cols + 1]! || 0));
      const lines = Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, f) => f).filter((f) => x[r * cols + f]! >= 0));
      const indptr = [0];
      for (const line of lines) indptr.push(indptr.at(-1)! + line.length);
      const all = [
        { data: x, shape: [rows, cols] as const },
        { format: 'csr' as const, indptr, indices: lines.flat(), data: x.filter((v) => v >= 0), shape: [rows, cols] as const },
      ];
      for (const treeMethod of ['hist', 'approx'] as const) {
        const [one, ...others] = [1, 3].flatMap((nthread) =>
          all.map((data) => digest(train({ nthread, treeMethod }, new DMatrix(data, { label }), { numBoostRound: 3 }).booster.save())),
        );
        assert.deepEqual(others, [one, one, one]);
      }
    }
  });

  test('for dense rows and nodes without any of them', () => {
    // Hessians of both signs leave more weight to the side without rows, whose sums are off by the last bits.
    const t = 1e-18;
    const x = [[0, 3], [3, 2], [2, 1], [3, 4], [NaN, NaN], [3, 2], [2, 4], [0, 3], [0, 2], [0, 3], [4, 3], [3, 2], [0, 2], [2, 2], [1, 2], [1, 2]];
    const grad = [-0.2, 0.1, 0.4, -0.4, -0.3, -0.2, -0.2, 0.1, 0.1, 0, 0.1, 0.3, -0.2, -0.1, -0.3, -0.1];
    const hess = [-0.1, t, 0.1, -0.1, 0.1, t, 0.1, 0.1, t, t, -0.1, t, t, t, t, 0.1];
    const params = { maxDepth: 0, maxLeaves: 200, regLambda: 0, minChildWeight: 0, baseScore: 0, maxCachedHistNode: 1 };
    const run = (nthread: number): string =>
      train({ ...params, nthread }, new DMatrix(x, { label: grad }), { numBoostRound: 1, customObjective: () => ({ grad, hess }) }).booster.dump()[0]!;
    // Nodes of up to this many rows share a unit.
    limits.rows = 2000;
    try {
      assert.equal(run(3), run(1));
    } finally {
      limits.rows = smallest.rows;
    }
  });

  test('for nodes with all rows but one', () => {
    const { x } = problem(3000, 3, 0);
    for (let i = 0; i < 3000; ++i) x[3 * i] = Number(i === 1000);
    const label = Float32Array.from({ length: 3000 }, (_, i) => (i === 1000 ? 1e4 : x[3 * i + 1]! + x[3 * i + 2]!));
    const run = (nthread: number): string => {
      const data = new DMatrix({ data: x, shape: [3000, 3] }, { label });
      return train({ nthread, maxDepth: 3, minChildWeight: 0, maxCachedHistNode: 1 }, data, { numBoostRound: 2 }).booster.dump({ withStats: true }).join();
    };
    const one = run(1);
    assert.match(one, /cover=2999/);
    assert.equal(run(3), one);
  });

  test('for sparse rows and nodes without any of them', () => {
    // Rows of 20 kinds with labels and weights of very different size. Rounding wins splits that part nothing.
    const next = numbers(4);
    const kinds = Array.from({ length: 20 }, () => ({
      level: 10 ** Math.floor(next() * 12 - 6),
      cells: Array.from({ length: 30 }, (_, f) => [f, Math.floor(next() * 6)] as const).filter(() => next() < 0.08),
    }));
    const rows = Array.from({ length: 400 }, () => kinds[Math.floor(next() * 20)]!);
    const indptr = [0];
    for (const { cells } of rows) indptr.push(indptr.at(-1)! + cells.length);
    const cells = rows.flatMap((r) => r.cells);
    const csr = { format: 'csr' as const, indptr, indices: cells.map((c) => c[0]), data: cells.map((c) => c[1]), shape: [400, 30] as const };
    const label = rows.map((r) => r.level * (1 + next() / 100));
    const weight = rows.map(() => 10 ** (-10 * next()));
    let empty = 0;
    const { build } = TreeTeam.prototype;
    TreeTeam.prototype.build = function (nodes) {
      if (nodes.every((n) => n.begin === n.end)) ++empty;
      build.call(this, nodes);
    };
    try {
      for (const growPolicy of ['lossguide', 'depthwise'] as const) {
        const params: Params = { growPolicy, maxLeaves: 200, maxDepth: 0, regLambda: 0, minChildWeight: 0, baseScore: 0, learningRate: 1 };
        const run = (nthread: number): string => digest(train({ ...params, nthread }, new DMatrix(csr, { label, weight }), { numBoostRound: 3 }).booster.save());
        assert.equal(run(3), run(1));
      }
    } finally {
      TreeTeam.prototype.build = build;
    }
    assert.ok(empty > 0);
  });

  test('when other data takes the room in between', () => {
    const next = numbers(6);
    const size = 1024;
    // All have as many values, but in other places.
    const matrix = (_: unknown, i: number): DMatrix => {
      const lines = Array.from({ length: size }, (_, r) => [0, 20, 40, 60].slice(0, (r + i) % 4 < 2 ? 4 : 2).map((f) => f + Math.floor(next() * 20)));
      const indptr = [0];
      for (const line of lines) indptr.push(indptr.at(-1)! + line.length);
      const indices = lines.flat();
      return new DMatrix({ format: 'csr', indptr, indices, data: indices.map(() => next()), shape: [size, 80] }, { label: lines.map((l) => (l[0]! % 5) + next()) });
    };
    const [d, ...others] = Array.from({ length: 6 }, matrix);
    const run = (nthread: number): string => {
      clear();
      const booster = new Booster({ nthread });
      for (let i = 0; i < 8; ++i) {
        booster.update(d!, i);
        for (const other of others.slice(0, i % 6)) booster.predict(other);
      }
      return digest(booster.save());
    };
    assert.equal(run(3), run(1));
  });

  test('to predictions, which stay the same', () => {
    const { x, y } = problem(2000, 5, 0);
    const { booster } = train({ nthread: 3 }, new DMatrix({ data: x, shape: [2000, 5] }, { label: y }), { numBoostRound: 5 });
    const first = { data: x.subarray(0, 5000), shape: [1000, 5] as const };
    const second = { data: x.subarray(5000), shape: [1000, 5] as const };
    for (const predict of [(d: typeof first) => booster.predict(d), (d: typeof first) => booster.predictLeaf(d), (d: typeof first) => booster.predictContributions(d)]) {
      const got = predict(first);
      const before = digest(got);
      predict(second);
      assert.equal(digest(got), before);
      assert.ok(got.buffer instanceof ArrayBuffer);
    }
  });

  test('with more units than one list holds', () => {
    limits.rows = 1;
    try {
      const rows = 60_000;
      const { x } = problem(rows, 4, 0);
      // Balanced splits give a level of thousands of nodes.
      const label = Float32Array.from({ length: rows }, (_, i) => x[4 * i]! + x[4 * i + 1]! + x[4 * i + 2]!);
      const run = (nthread: number, maxBin: number, maxDepth: number): string => {
        const d = new DMatrix({ data: x, shape: [rows, 4] }, { label });
        return digest(train({ nthread, maxDepth, maxBin, minChildWeight: 0, regLambda: 0 }, d, { numBoostRound: 1 }).booster.save());
      };
      for (const [maxBin, maxDepth] of [[99, 15], [5000, 9]] as const) assert.equal(run(3, maxBin, maxDepth), run(1, maxBin, maxDepth));
    } finally {
      limits.rows = smallest.rows;
    }
  });

  test('with exact splits of many nodes', () => {
    const { x } = problem(9000, 6, 0);
    const label = Float32Array.from({ length: 9000 }, (_, i) => x[6 * i]! + x[6 * i + 1]! + x[6 * i + 2]!);
    const run = (nthread: number): string => {
      const d = new DMatrix({ data: x, shape: [9000, 6] }, { label });
      return digest(train({ nthread, treeMethod: 'exact', maxDepth: 10, minChildWeight: 0, regLambda: 0 }, d, { numBoostRound: 2 }).booster.save());
    };
    assert.equal(run(3), run(1));
  });

  test('with zeros of both signs', () => {
    const next = numbers(5);
    const x = Float32Array.from({ length: 6000 }, () => [-0, 0, -1, 1, 2][Math.floor(next() * 5)]!);
    const y = Float32Array.from({ length: 1000 }, (_, i) => x[6 * i]! * x[6 * i + 1]! + x[6 * i + 2]!);
    const run = (nthread: number): string => {
      const d = new DMatrix({ data: x, shape: [1000, 6] }, { label: y });
      return digest(train({ nthread, maxBin: 4 }, d, { numBoostRound: 3 }).booster.save());
    };
    assert.equal(run(3), run(1));
  });

  test('for categories, sparse rows and base margins', () => {
    const next = numbers(8);
    const rows = Array.from({ length: 3000 }, () => ({ city: ['Hue', 'Oslo', 'Lima', null][Math.floor(next() * 4)]!, size: next(), age: next() < 0.2 ? null : next() }));
    const label = rows.map((r) => (r.city === 'Oslo' ? 1 : 0) + r.size);
    const baseMargin = rows.map((_, i) => (i % 5) / 10);
    // Other rows first give the categories other codes.
    const reversed = rows.slice().reverse();
    const run = (nthread: number): string[] => {
      const d = new DMatrix(rows, { label, baseMargin });
      const { booster } = train({ nthread, maxDepth: 5 }, d, { numBoostRound: 5 });
      const other = new DMatrix(reversed.filter((r) => r.city !== 'Hue'));
      return [booster.save(), booster.predict(rows), booster.predict(other), booster.predictContributions(d)].map(digest);
    };
    assert.deepEqual(run(3), run(1));
  });

  test('when it changes between rounds and models take turns', () => {
    const { x, y } = problem(3000, 6, 0.1);
    const classes: Params = { objective: 'multi:softprob', numClass: 3 };
    const own: CustomObjective = (margin) => ({ grad: margin.map((m, i) => m - (i % 3)), hess: margin.map(() => 1) });
    const run = (plan: readonly number[]): string[] => {
      const d = new DMatrix({ data: x, shape: [3000, 6] }, { label: y });
      const models: [Booster, CustomObjective?][] = [
        [new Booster({ maxDepth: 4 })],
        [new Booster({ maxDepth: 5, maxBin: 64, treeMethod: 'approx' })],
        [new Booster({ treeMethod: 'exact' })],
        [new Booster({ ...classes, multiStrategy: 'multi_output_tree' })],
        [new Booster({ maxDepth: 3 }), own],
        [new Booster(classes), own],
      ];
      plan.forEach((nthread, i) => models.forEach(([b, objective]) => b.setParams({ nthread }).update(d, i, objective)));
      return models.map(([b]) => digest(b.setParams({ nthread: 1 }).save()));
    };
    const one = run([1, 1, 1, 1, 1, 1]);
    assert.deepEqual(run([3, 1, 4, 4, 1, 2]), one);
    assert.deepEqual(run([1, 3, 3, 2, 2, 1]), one);
  });

  test('when a model with many outputs uses the bins of another one', () => {
    const { x } = problem(2000, 4, 0);
    const run = (nthread: number): string[] => {
      const d = new DMatrix({ data: x, shape: [2000, 4] }, { label: Array.from({ length: 2000 }, (_, i) => i % 40) });
      const params: Params = { nthread, maxDepth: 9, minChildWeight: 0, regLambda: 0 };
      const outputs: Params = { objective: 'multi:softprob', numClass: 40, multiStrategy: 'multi_output_tree' };
      const models = [params, { ...params, ...outputs }, params].map((p) => train(p, d, { numBoostRound: 1 }).booster);
      return models.map((b) => digest(b.setParams({ nthread: 1 }).save()));
    };
    assert.deepEqual(run(3), run(1));
  });

  test('when models train at the same time', async () => {
    const { x, y } = problem(3000, 6, 0);
    const d = new DMatrix({ data: x, shape: [3000, 6] }, { label: y });
    const run = async (all: readonly number[]): Promise<string[]> => {
      const models = await Promise.all(all.map((nthread, seed) => trainAsync({ nthread, seed, subsample: 0.7 }, d, { numBoostRound: 6 })));
      return models.map(({ booster }) => digest(booster.save()));
    };
    assert.deepEqual(await run([3, 1, 4, 2]), await run([1, 1, 1, 1]));
  });

  test('when an objective uses a model of its own', () => {
    const { x, y } = problem(2000, 6, 0);
    const run = (nthread: number, inner: number): string => {
      const d = new DMatrix({ data: x, shape: [2000, 6] }, { label: y });
      const { booster: teacher } = train({ nthread: inner }, d, { numBoostRound: 3 });
      const customObjective: CustomObjective = (margin) => {
        const goal = teacher.predict(d);
        return { grad: margin.map((m, i) => m - goal[i]!), hess: margin.map(() => 1) };
      };
      return digest(train({ nthread }, d, { numBoostRound: 4, customObjective }).booster.save());
    };
    const one = run(1, 1);
    for (const [nthread, inner] of [[3, 1], [1, 3], [3, 2], [2, 3]] as const) assert.equal(run(nthread, inner), one);
  });

  test('when it is left open', () => {
    // Real limits: the first round starts the workers, and only some of its loops are large enough for them.
    Object.assign(limits, usual);
    try {
      const [rows, cols] = [40_000, 30];
      const { x, y } = problem(rows, cols, 0);
      const customObjective: CustomObjective = (margin) => ({ grad: margin.map((m, i) => m - y[i]![0]!), hess: margin.map(() => 1) });
      const run = (nthread: number | undefined): string => {
        const d = new DMatrix({ data: x, shape: [rows, cols] }, { label: y });
        const { booster, history } = train({ nthread }, d, { numBoostRound: 4, customObjective, evals: { train: d } });
        return digest(booster.save()) + JSON.stringify(history);
      };
      const one = run(1);
      limits.most = 4;
      assert.equal(run(undefined), one);
      assert.equal(run(undefined), one);
    } finally {
      Object.assign(limits, smallest);
    }
  });

  test('for sparse rows with a million categories', () => {
    const next = numbers(17);
    const rows = 3000;
    const indptr = [0];
    const indices: number[] = [];
    const data: number[] = [];
    for (let r = 0; r < rows; ++r) {
      indices.push(0);
      data.push(r === 0 ? 1_100_000 : Math.floor(next() * 40) * 27_500);
      for (let f = 1; f < 30; ++f) if (next() < 0.05) indices.push(f), data.push(next());
      indptr.push(data.length);
    }
    const label = indptr.slice(0, -1).map((at) => (data[at]! > 550_000 ? 1 : 0));
    const run = (nthread: number): string => {
      const featureTypes = ['c' as const, ...Array.from({ length: 29 }, () => 'q' as const)];
      const d = new DMatrix({ format: 'csr', indptr, indices, data, shape: [rows, 30] }, { label, featureTypes });
      return digest(train({ nthread, maxDepth: 2, minChildWeight: 0 }, d, { numBoostRound: 1 }).booster.save());
    };
    assert.equal(run(3), run(1));
  });

  test('in cross validation', () => {
    const { x, y } = problem(2000, 6, 0);
    const run = (nthread: number): object => {
      const d = new DMatrix({ data: x, shape: [2000, 6] }, { label: y });
      const { train: a, test: b } = cv({ objective: 'binary:logistic', nthread }, d, { numBoostRound: 5, nfold: 3, stratified: true });
      return { a, b };
    };
    assert.deepEqual(run(3), run(1));
  });

  test('for mistakes in the labels', () => {
    const { x } = problem(9000, 5, 0);
    const matrix = (bad: number): DMatrix =>
      new DMatrix({ data: x, shape: [9000, 5] }, { label: Array.from({ length: 9000 }, (_, i) => (i >= 6000 && i % 2 === 0 ? bad : i % 3)) });
    const { booster } = train({ objective: 'multi:softprob', numClass: 3 }, matrix(0), { numBoostRound: 1 });
    for (const nthread of [1, 3]) {
      assert.throws(() => booster.setParams({ nthread }).evaluate(matrix(7)), failure('ERR_INVALID_DATA', /from 0 to 2 for `mlogloss`. Found 7/));
    }
  });

  test('for mistakes in the model', () => {
    const { x, y } = problem(400, 4, 0);
    const d = new DMatrix({ data: x, shape: [400, 4] }, { label: y });
    const model = JSON.parse(train({}, d, { numBoostRound: 3 }).booster.save('json')) as { learner: { gradient_booster: { model: { trees: { sum_hessian: number[] }[] } } } };
    for (const tree of model.learner.gradient_booster.model.trees) tree.sum_hessian[1] = -1;
    const broken = Booster.load(model as Parameters<typeof Booster.load>[0]);
    for (const nthread of [1, 3]) {
      assert.throws(() => broken.setParams({ nthread }).predictContributions(d), failure('ERR_INVALID_MODEL', /non-negative cover/));
    }
  });

  test('to bins, which serve fewer threads as well', () => {
    const { x } = problem(1000, 4, 0);
    const data = new Dataset({ kind: 'dense', nRow: 1000, nCol: 4, nnz: 4000, values: x });
    const bins = (nthread: number): object => withThreads(nthread, () => data.histBins(16));
    const one = bins(1);
    const several = bins(4);
    assert.notEqual(several, one);
    for (const nthread of [1, 3, 2, 4, 1]) assert.equal(bins(nthread), several);
  });
});

describe('parts of sparse data', () => {
  test('have about as many values each', () => {
    assert.deepEqual(divide([1, 1, 1, 1], 2), [0, 2, 4]);
    assert.deepEqual(divide([9, 1, 1, 1], 2), [0, 1, 4]);
    assert.deepEqual(divide([1, 1, 1, 9], 3), [0, 3, 4]);
    assert.deepEqual(divide([5, 5], 8), [0, 1, 2]);
    assert.deepEqual(divide([0, 0, 0], 2), [0, 1, 3]);
    assert.deepEqual(divide([7], 4), [0, 1]);
  });

  test('add up to the whole', () => {
    // Every feature has two bins. The third one has no values, and the last row is empty.
    const lines = [[0, 3, 7, 8], [1, 2, 6], [], [3], [6, 9], [0, 2, 7, 9], []];
    const rowPtr = Float64Array.from([0, ...lines.map((_, i) => lines.slice(0, i + 1).flat().length)]);
    const bins = {
      rowPtr, rowBins: Uint32Array.from(lines.flat()),
      ptrs: Uint32Array.from([0, 2, 4, 6, 8, 10]),
      featureOfBin: Uint32Array.from({ length: 10 }, (_, b) => b >> 1),
    };
    const data = Float32Array.from({ length: 2 * lines.length }, (_, i) => 1 / (i + 3));
    const rows = Uint32Array.from([5, 0, 1, 2, 3, 4, 6]);
    for (const features of [[0, 5], [0, 1, 5], [0, 2, 3, 5], [0, 1, 2, 3, 4, 5]].map((f) => Uint32Array.from(f))) {
      const n = features.length - 1;
      const parts = { features, before: new Uint32Array(lines.length * n) };
      splitRows(bins, parts);
      for (const [beg, end] of [[0, 7], [1, 4], [3, 4], [6, 7]] as const) {
        const whole = new Float64Array(20);
        addRows(bins, data, 0, rows, beg, end, whole);
        for (const step of [1, 2, n]) {
          const sum = new Float64Array(20);
          const used = new Uint8Array(5).fill(7);
          for (let p = 0; p < n; p += step) {
            const last = Math.min(n, p + step);
            addParts(bins, parts, p, last, data, 0, rows, beg, end, sum);
            markParts(bins, parts, p, last, rows, beg, end, used);
          }
          assert.deepEqual(sum, whole);
          for (let f = 0; f < 5; ++f) assert.ok(used[f] === 1 || (used[f] === 0 && whole.slice(4 * f, 4 * f + 4).every((v) => v === 0)));
          if (n === 5 && step === 5) assert.deepEqual([...used], [0, 1, 2, 3, 4].map((f) => (whole.slice(4 * f, 4 * f + 4).some((v) => v !== 0) ? 1 : 0)));
        }
      }
    }
  });
});

describe('the pool', () => {
  const tree = new RegTree(1, 1);

  test('runs every unit once, on all threads', () => {
    const rows = 1 << 16;
    const margins = new Float32Array(new SharedArrayBuffer(4 * rows));
    const leaf = new Int32Array(new SharedArrayBuffer(4 * rows));
    tree.splitCond[0] = 1;
    withThreads(4, () => {
      assert.equal(threads(1), 4);
      for (let i = 0; i < 50; ++i) addTree(margins, 1, tree, 0, leaf);
    });
    assert.ok(margins.every((v) => v === 50));
  });

  test('reports a unit that fails and goes on', () => {
    // Trees without leaves make the units of the first loop fail.
    const broken = Object.assign(Object.create(RegTree.prototype) as RegTree, { splitCond: null });
    const margins = new Float32Array(new SharedArrayBuffer(4096));
    const leaf = new Int32Array(new SharedArrayBuffer(4096));
    withThreads(3, () => {
      assert.throws(() => addTree(margins, 1, broken, 0, leaf), Interrupted);
      assert.throws(() => reliably(() => addTree(margins, 1, broken, 0, leaf)), TypeError);
      assert.equal(threads(1), 3);
      addTree(margins, 1, tree, 0, leaf);
    });
  });

  test('goes on after workers alone fail', () => {
    const nothing: Kind<object, null> = { id: ANSWERS.id, attach: () => null, run: () => {} };
    const margins = new Float32Array(new SharedArrayBuffer(1 << 18));
    const leaf = new Int32Array(new SharedArrayBuffer(1 << 18));
    tree.splitCond[0] = 1;
    withThreads(3, () => {
      threads(1);
      let failed = false;
      for (const end = Date.now() + 10_000; !failed && Date.now() < end; ) {
        try {
          // The workers miss the matrix.
          parallel(nothing, {}, 0, 5000, 3);
        } catch (e) {
          failed = /undefined/.test((e as Error).message);
        }
      }
      assert.ok(failed);
      for (let i = 0; i < 20; ++i) addTree(margins, 1, tree, 0, leaf);
    });
    assert.ok(margins.every((v) => v === 20));
  });

  test('keeps the threads of the work around', () => {
    withThreads(4, () => {
      withThreads(2, () => assert.equal(threads(1), 2));
      assert.equal(threads(1), 4);
    });
  });

  test('has as many threads as there are cores at most', () => {
    withThreads(64, () => assert.equal(threads(1), smallest.most));
    withThreads(-1, () => assert.equal(threads(1), smallest.most));
    withThreads(0, () => assert.equal(threads(1), smallest.most));
    withThreads(2, () => assert.equal(threads(1), 2));
  });

  test('keeps the number of threads until the work is done', () => {
    const inside = (nthread: number, ...cells: number[]): number[] => withThreads(nthread, () => cells.map((n) => threads(n)));
    limits.threads = 1000;
    try {
      // Nobody else has a team of four with an open number.
      Object.assign(limits, { most: 4, idle: 1 });
      return new Promise<void>((resolve) => {
        inside(2, 1000);
        setTimeout(() => {
          assert.deepEqual(inside(0, 1000, 4000, 1000), [1, 4, 1]);
          assert.deepEqual(inside(0, 1000, 4000, 1000), [4, 4, 4]);
          // Work for one thread does not keep the workers from ending.
          const again = setInterval(() => inside(1, 1e9), 1);
          setTimeout(() => {
            clearInterval(again);
            assert.deepEqual(inside(0, 1000), [1]);
            resolve();
          }, 100);
        }, 100);
      }).finally(() => Object.assign(limits, smallest, { idle: usual.idle }));
    } catch (e) {
      Object.assign(limits, smallest, { idle: usual.idle });
      throw e;
    }
  });

  test('starts for smaller data when it would have been of use for a while', () => {
    const inside = (nthread: number, cells: number, ms = 0): number =>
      withThreads(nthread, () => {
        const n = threads(cells);
        for (const end = Date.now() + ms; Date.now() < end; );
        return n;
      });
    // Nobody has a team of this size.
    Object.assign(limits, { most: 5, threads: 1000, patience: 30, sharing: 1 });
    const { now } = Date;
    try {
      assert.deepEqual([inside(0, 999, 40), inside(1, 1e9, 40), inside(0, 1000, 40)], [1, 1, 1]);
      // Works of long ago do not count.
      Date.now = () => now() + 2 * usual.idle;
      assert.deepEqual([20, 20, 0].map((ms) => inside(0, 1000, ms)), [1, 1, 5]);
    } finally {
      Date.now = now;
      Object.assign(limits, smallest, { patience: usual.patience, sharing: usual.sharing });
    }
  });

  test('leaves small work to one thread', () => {
    Object.assign(limits, usual);
    try {
      withThreads(6, () => assert.equal(threads(1000), 1));
      withThreads(1, () => assert.equal(threads(1e12), 1));
    } finally {
      Object.assign(limits, smallest);
    }
  });

  test('runs everything on the calling thread when asked to', () => {
    const seen: number[] = [];
    const kind: Kind<object, object> = { id: 5, attach: (raw) => raw, run: (_own, _op, unit) => void seen.push(unit) };
    withThreads(2, () => {
      threads(1);
      parallel(kind, {}, 0, 4, 1);
    });
    assert.deepEqual(seen, [0, 1, 2, 3]);
  });

  test('accepts the settings of `nthread`', () => {
    const { x, y } = problem(500, 4, 0);
    const d = new DMatrix({ data: x, shape: [500, 4] }, { label: y });
    const scores = [undefined, -1, 0, 1, 2, 1000].map((nthread) => train({ nthread }, d, { numBoostRound: 2 }).booster.predict(d).join());
    assert.equal(new Set(scores).size, 1);
    assert.throws(() => new Booster({ nthread: 1.5 }), failure('ERR_INVALID_PARAMETER', /nthread/));
  });
});

describe('shared memory', () => {
  /** Counts what `work` creates anew. */
  function created(work: () => void): number {
    let n = 0;
    const count = <T extends new (...args: never[]) => object>(type: T): T => new Proxy(type, { construct: (t, args) => (++n, new t(...(args as never[]))) });
    const { SharedArrayBuffer: buffer } = globalThis;
    const { WebAssembly: wasm } = globalThis as unknown as { WebAssembly: { Memory: new () => object } };
    const { Memory } = wasm;
    globalThis.SharedArrayBuffer = count(buffer);
    wasm.Memory = count(Memory);
    try {
      work();
    } finally {
      globalThis.SharedArrayBuffer = buffer;
      wasm.Memory = Memory;
    }
    return n;
  }

  test('serves one work after another', () => {
    const size = 3000;
    const { x, y } = problem(size, 6, 0.1);
    const matrix = (cols: number): DMatrix => new DMatrix({ data: x.slice(0, size * cols), shape: [size, cols] }, { label: y });
    const indptr = Array.from({ length: size + 1 }, (_, i) => 2 * i);
    const indices = indptr.slice(1).flatMap((i) => [i % 40, 40 + (i % 57)]);
    const sparse = (): DMatrix => new DMatrix({ format: 'csr', indptr, indices, data: x.slice(0, 2 * size).map((v) => v || 1), shape: [size, 97] }, { label: y });
    const { booster } = train({ nthread: 3 }, matrix(6), { numBoostRound: 3 });
    const works: Record<string, () => unknown> = {
      hist: () => train({ nthread: 3 }, matrix(6), { numBoostRound: 3, evals: { valid: matrix(6) } }),
      approx: () => train({ nthread: 3, treeMethod: 'approx' }, matrix(6), { numBoostRound: 3 }),
      exact: () => train({ nthread: 3, treeMethod: 'exact' }, matrix(6), { numBoostRound: 3 }),
      forest: () => train({ nthread: 3, numParallelTree: 4, subsample: 0.5 }, matrix(5), { numBoostRound: 2 }),
      sparse: () => train({ nthread: 3 }, sparse(), { numBoostRound: 3 }),
      ranking: () => train({ nthread: 3, objective: 'rank:ndcg' }, matrix(4).set({ label: y.map((v) => v[0]!), group: [size / 2, size / 2] }), { numBoostRound: 2 }),
      cv: () => cv({ nthread: 3 }, matrix(6), { numBoostRound: 3, nfold: 5 }),
      predictions: () => [booster.predict(matrix(6)), booster.predict({ data: x, shape: [size, 6] }), booster.predictContributions(matrix(6))],
    };
    for (const [name, work] of Object.entries(works)) {
      for (let i = 0; i < 5; ++i) work();
      assert.equal(created(() => (work(), work(), work())), 0, name);
    }
    // Other sizes need others only at first.
    const all = (): void => Object.values(works).forEach((work) => work());
    all();
    all();
    assert.equal(created(all), 0);
  });

  test('is free after the work, or kept until others need the room', () => {
    clear();
    const first = scoped(() => share(10_000));
    assert.ok(scoped(() => share(9000)) === first);
    scoped(() => {
      const outer = share(10_000);
      const inner = scoped(() => share(10_000));
      assert.ok(inner !== outer);
      assert.ok(share(10_000) === inner);
    });
    // Large pieces are not for small things.
    clear();
    scoped(() => share(1e6));
    assert.ok(scoped(() => share(5000)).byteLength < 1e5);

    const all = (): Kept<SharedArrayBuffer>[] => Array.from({ length: 6 }, () => new Kept<SharedArrayBuffer>());
    let made = 0;
    const use = (k: Kept<SharedArrayBuffer>): SharedArrayBuffer => k.get(() => (++made, share(10_000)));
    /** How many of these are made anew when each is the work of its own. */
    const turn = (things: readonly Kept<SharedArrayBuffer>[]): number => {
      made = 0;
      for (const k of things) scoped(() => use(k));
      return made;
    };
    // One work goes on using all it has seen, no matter when that was made.
    const things = all();
    scoped(() => use(things[0]!));
    const seen = scoped(() => things.map(use));
    assert.equal(new Set(seen).size, 6);
    scoped(() => assert.ok(things.every((k, i) => use(k) === seen[i])));
    assert.equal(made, 6);

    // Works inside of it are parts of it.
    const parts = all();
    made = 0;
    scoped(() => {
      for (const k of parts) scoped(() => use(k));
      for (const k of parts) scoped(() => use(k));
    });
    assert.equal(made, 6);

    // In works that take turns those go first that nobody has used for the longest time.
    clear();
    const [a, b, c, d, e] = all();
    assert.equal(turn([a!, b!, c!, a!, d!]), 4);
    assert.equal(turn([a!, c!, d!]), 0);
    // Several pieces of one thing take the room of one.
    const large = new Kept<unknown>();
    scoped(() => large.get(() => Array.from({ length: 5 }, () => share(10_000))));
    assert.equal(turn([c!, d!]), 0);
    large.drop();
    // Ordinary memory takes no room.
    for (const k of all()) scoped(() => new Kept<object>().get(() => k));
    assert.equal(turn([e!, c!, d!]), 1);
    // What comes back finds more room, until there is enough for all.
    clear();
    const others = all();
    assert.deepEqual([1, 2, 3, 4, 5].map(() => turn(others)), [6, 3, 0, 0, 0]);
    // Those that are new do not add to them.
    const pieces = new Set<SharedArrayBuffer>();
    for (let i = 0; i < 50; ++i) scoped(() => pieces.add(use(new Kept())));
    assert.ok(pieces.size <= 8, `${pieces.size}`);
    // They take the room back, so that only three of them are there in the end.
    const latest = Array.from({ length: 10 }, () => new Kept<SharedArrayBuffer>());
    turn(latest);
    made = 0;
    scoped(() => latest.forEach(use));
    assert.equal(made, 7);
    assert.throws(() => scoped(() => things[0]!.get(() => { throw new RangeError('no'); }, () => false)), RangeError);
    scoped(() => use(things[0]!));
  });

  test('goes away with the workers', async () => {
    const work = (): SharedArrayBuffer => withThreads(3, () => (threads(1), share(1e5)));
    limits.idle = 1;
    try {
      const piece = work();
      assert.ok(work() === piece);
      await new Promise((resolve) => setTimeout(resolve, 50));
      assert.ok(work() !== piece);
    } finally {
      limits.idle = usual.idle;
    }
  });

  test('goes away when a step fails on one thread as well', () => {
    withThreads(3, () => {
      threads(1);
      const [first] = [scoped(() => share(1e5))];
      // A mistake of the caller, which one thread finds once more.
      assert.throws(() => reliably(() => { throw threads(1) > 1 ? new Interrupted('') : new TypeError('no'); }), TypeError);
      assert.equal(threads(1), 3);
      assert.ok(scoped(() => share(1e5)) !== first);
    });
  });

  test('that is missing in any place leaves the work to one thread', () => {
    const warnings: string[] = [];
    const before = setWarningHandler((m) => void warnings.push(m));
    const { Buffer: ordinary } = globalThis;
    const { allocUnsafeSlow } = ordinary;
    const { x, y } = problem(3000, 6, 0);
    const run = (nthread: number): string => {
      const { booster } = train({ nthread }, new DMatrix({ data: x, shape: [3000, 6] }, { label: y }), { numBoostRound: 2 });
      return digest(booster.save());
    };
    const one = run(1);
    limits.pause = -1;
    try {
      clear();
      ordinary.allocUnsafeSlow = () => { throw new RangeError('Array buffer allocation failed'); };
      assert.equal(run(3), one);
      ordinary.allocUnsafeSlow = allocUnsafeSlow;
      // Arrays of one thread need room as well. It is missing for others only as long as there are several.
      const short = (): number => {
        if (threads(1) > 1) throw new RangeError('Array buffer allocation failed');
        return 5;
      };
      assert.equal(withThreads(3, () => reliably(short)), 5);
      // The caller gets to know what does not fit, and the reason comes along.
      const told = (): number => {
        if (threads(1) > 1) throw unsupported('no room for 15 rows', new RangeError('Array buffer allocation failed'));
        return 6;
      };
      assert.equal(withThreads(3, () => reliably(told)), 6);
      const always = (): never => { throw new RangeError('no'); };
      for (const nthread of [1, 3]) assert.throws(() => withThreads(nthread, () => reliably(always)), RangeError);
    } finally {
      ordinary.allocUnsafeSlow = allocUnsafeSlow;
      limits.pause = usual.pause;
      setWarningHandler(before);
    }
    assert.deepEqual([...new Set(warnings)], ['There is too little memory for more threads.', 'Array buffer allocation failed'].map((m) => `One thread does the work: ${m}`));
  });

  test('that is missing for a linear model does not end its training', () => {
    const before = setWarningHandler(null);
    const { x, y } = problem(500, 4, 0);
    const { forLinear } = Dataset.prototype;
    let failures = 0;
    const run = (nthread: number, params: Params, failing: number): string => {
      const d = new DMatrix({ data: x, shape: [500, 4] }, { label: y });
      const booster = new Booster({ nthread, booster: 'gblinear', updater: 'coord_descent', ...params });
      let round = 0;
      Dataset.prototype.forLinear = function (blocks) {
        if (round === failing && threads(1) > 1) {
          ++failures;
          throw new RangeError('Array buffer allocation failed');
        }
        return forLinear.call(this, blocks);
      };
      try {
        while (++round < 6) booster.update(d, round - 1);
      } finally {
        Dataset.prototype.forLinear = forLinear;
      }
      return digest(booster.save());
    };
    limits.pause = -1;
    try {
      for (const params of [{ tolerance: 1e-4 }, { featureSelector: 'greedy' }, { featureSelector: 'shuffle' }] satisfies Params[]) {
        const one = run(1, params, 0);
        for (const failing of [1, 2, 4]) assert.equal(run(3, params, failing), one);
      }
      assert.equal(failures, 9);
    } finally {
      limits.pause = usual.pause;
      setWarningHandler(before);
    }
  });

  test('that is missing for predictions is told along with the reason', () => {
    assert.throws(() => allocate(2 ** 40, 1), (e: Error) => /no room/.test(e.message) && e.cause instanceof RangeError);
  });

  test('that is missing for the second tree of a round leaves the margins alone', () => {
    const before = setWarningHandler(null);
    const [rows, cols] = [3000, 20];
    const { x, w } = problem(rows, cols, 0);
    const label = w.map((v) => Math.floor(3 * (v - 0.5)));
    // Several threads grow the trees, one adds them to the margins.
    Object.assign(limits, { threads: 30_000, pause: -1 });
    const { positions } = TreeTeam.prototype;
    const run = (nthread: number, failing: number): string => {
      const d = new DMatrix({ data: x, shape: [rows, cols] }, { label });
      const booster = new Booster({ nthread, objective: 'multi:softprob', numClass: 3 });
      let trees = 0;
      TreeTeam.prototype.positions = function (leaves) {
        if (++trees === failing) throw new RangeError('Array buffer allocation failed');
        return positions.call(this, leaves);
      };
      try {
        for (let i = 0; i < 4; ++i) booster.update(d, i);
      } finally {
        TreeTeam.prototype.positions = positions;
      }
      assert.equal(trees > 0, nthread > 1);
      return digest(booster.save());
    };
    try {
      const one = run(1, 0);
      for (const failing of [0, 4, 5, 6]) assert.equal(run(3, failing), one, `${failing}`);
    } finally {
      Object.assign(limits, { threads: smallest.threads, pause: usual.pause });
      setWarningHandler(before);
    }
  });

  test('has pieces of less than 4 GB, whose places Node hands over right', () => {
    const { SharedArrayBuffer: buffer } = globalThis;
    const most = 2 ** 32 - 65536;
    const sizes: number[] = [];
    clear();
    globalThis.SharedArrayBuffer = new Proxy(buffer, { construct: (_, [size]: [number]) => { sizes.push(size); throw new RangeError('no'); } });
    try {
      for (const bytes of [1e9, 3e9, most]) assert.throws(() => scoped(() => share(bytes)), /too little memory/);
      for (const bytes of [most + 1, 5e9]) assert.throws(() => scoped(() => share(bytes)), /up to 4 GB/);
      for (const bytes of [3e9, most + 1]) scoped(() => shareKernel(bytes, (size) => (sizes.push(size), null)));
    } finally {
      globalThis.SharedArrayBuffer = buffer;
    }
    assert.deepEqual(sizes, [2 ** 30, 1e9, most, 3e9, most, most, most, 3e9]);
  });

  test('of others is copied when it is too large', () => {
    const own = scoped(() => toShared(Float32Array.of(1, 2)));
    assert.equal(toShared(own), own);
    // A buffer of this size takes room from the machine only where somebody writes.
    const large = new Float32Array(new SharedArrayBuffer(2 ** 32 + 4096), 2 ** 32 + 8, 3);
    large.set([5, 6, 7]);
    const copy = scoped(() => toShared(large));
    assert.notEqual(copy.buffer, large.buffer);
    assert.deepEqual([...copy], [5, 6, 7]);
  });

  test('that is short keeps the gradient elsewhere, or leaves the bins to one thread', () => {
    const { x, y } = problem(3000, 6, 0);
    const run = (nthread: number, multiStrategy: Params['multiStrategy']): string =>
      digest(train({ nthread, multiStrategy }, new DMatrix({ data: x, shape: [3000, 6] }, { label: y }), { numBoostRound: 3 }).booster.save());
    const wasm = (globalThis as unknown as { WebAssembly: { Memory: new (size: { shared?: boolean }) => object } }).WebAssembly;
    const { Memory } = wasm;
    for (const strategy of ['one_output_per_tree', 'multi_output_tree'] as const) {
      const one = run(1, strategy);
      // Two sizes are tried with the gradient, and two without it.
      for (const [failing, made] of [[0, 1], [1, 1], [2, 1], [3, 1], [4, 0]] as const) {
        let left: number = failing;
        let shared = 0;
        clear();
        wasm.Memory = new Proxy(Memory, {
          construct: (t, [size]: [{ shared?: boolean }]) => {
            if (size.shared && left-- > 0) throw new RangeError('no');
            shared += size.shared ? 1 : 0;
            return new t(size);
          },
        });
        try {
          assert.equal(run(3, strategy), one, `${strategy} ${failing}`);
        } finally {
          wasm.Memory = Memory;
        }
        assert.equal(shared, made, `${strategy} ${failing}`);
      }
    }
  });

  test('that is missing leaves the work to one thread', () => {
    const { x, y } = problem(3000, 6, 0);
    const run = (nthread: number): string => {
      const d = new DMatrix({ data: x, shape: [3000, 6] }, { label: y });
      const { booster } = train({ nthread, subsample: 0.7, samplingMethod: 'gradient_based', objective: 'binary:logistic' }, d, { numBoostRound: 3 });
      return [booster.save(), booster.predict(d)].map(digest).join();
    };
    const one = run(1);
    const { SharedArrayBuffer: buffer } = globalThis;
    const warnings: string[] = [];
    const before = setWarningHandler((m) => void warnings.push(m));
    // Nothing is free, and new memory runs out sooner or later.
    const hold = <T>(work: () => T): T => scoped(() => (Array.from({ length: 200 }, (_, i) => share(2 ** (12 + (i % 10)))), work()));
    try {
      for (const left of [0, 1, 4, 9, 15, 25]) {
        let n = left;
        const Limited = new Proxy(buffer, { construct: (t, [size]: [number]) => { if (n-- <= 0) throw new RangeError('Array buffer allocation failed'); return new t(size); } });
        hold(() => {
          globalThis.SharedArrayBuffer = Limited;
          // Threads get another chance at once.
          limits.pause = -1;
          try {
            assert.equal(run(3), one, `${left}`);
          } finally {
            globalThis.SharedArrayBuffer = buffer;
            limits.pause = usual.pause;
          }
        });
      }
    } finally {
      setWarningHandler(before);
    }
    assert.ok(warnings.length > 0);
    for (const m of warnings) assert.match(m, /^One thread does the work: (There is too little memory for more threads\.|Array buffer allocation failed)$/);
  });
});

describe('programs', () => {
  const root = fileURLToPath(new URL('..', import.meta.url));
  const folder = mkdtempSync(join(tmpdir(), 'xgboost-typescript-'));
  after(() => rmSync(folder, { recursive: true, force: true }));
  /** Copies the library and changes a line of a file. */
  const copy = (name: string, file?: string, before = '', after = ''): void => {
    cpSync(join(root, 'src'), join(folder, name), { recursive: true });
    if (file === undefined) return;
    const path = join(folder, name, file);
    const text = readFileSync(path, 'utf8');
    assert.ok(text.includes(before));
    writeFileSync(path, text.replace(before, () => after));
  };
  copy('whole');
  copy('part');
  unlinkSync(join(folder, 'part/threads/worker.ts'));
  copy('bundled', 'threads/pool.ts', '= import.meta;', "= { url: 'file:///app.js' };");
  // The second thread fails, or ends, in the middle of a loop of the kind and at the time that the program sets.
  copy(
    'trouble',
    'threads/worker.ts',
    'kind!.run(own, control[OP]!, unit);',
    `const { env, exit } = (globalThis as any).process;
      const left = (globalThis as any).left ??= { units: Number(env.UNITS) };
      if (thread === 1 && String(kind!.id) === env.KIND && left.units-- === 0) {
        if (env.TROUBLE === 'exit') exit(1);
        if (env.TROUBLE === 'crash') port.postMessage = () => { throw new Error('gone'); };
        throw new RangeError('Array buffer allocation failed');
      }
      kind!.run(own, control[OP]!, unit);`,
  );
  writeFileSync(join(folder, 'package.json'), '{ "type": "module" }');
  const program = (library: string): string => `
    import { DMatrix, setWarningHandler, train } from './${library}/index.ts';
    import { limits } from './${library}/threads/pool.ts';
    Object.assign(limits, ${JSON.stringify(smallest)});
    const warnings = [];
    setWarningHandler((m) => warnings.push(m));
    const x = Array.from({ length: 2000 }, (_, i) => [i % 97, (i * i) % 89, i % 13]);
    const once = () => train({ nthread: 3 }, new DMatrix(x, { label: x.map((r) => r[0] * r[1]) }), { numBoostRound: 5 }).booster.predict(x).reduce((a, b) => a + b);
    const first = once();
    // Slow machines take seconds to start a worker, or to find out that they cannot.
    for (let i = 0; i < ${library === 'whole' ? 3 : 300} && warnings.length === 0; ++i) await new Promise((resolve) => setTimeout(resolve, 100));
    console.log(JSON.stringify({ same: first === once(), first, warnings: warnings.length }));
  `;
  const start = async (name: string, text: string, env: Record<string, string> = {}): Promise<unknown> => {
    // Another process may be reading it.
    const path = join(folder, `${name}.mjs`);
    if (!existsSync(path)) writeFileSync(path, text);
    const options = { cwd: folder, timeout: 60_000, env: { ...process.env, ...env } };
    return JSON.parse((await promisify(execFile)(process.execPath, ['--no-warnings', `${name}.mjs`], options)).stdout);
  };
  interface Result {
    same: boolean;
    first: number;
    warnings: number;
  }
  const run = (library: string): Promise<Result> => start(library, program(library)) as Promise<Result>;

  test('end by themselves, and work without the file of the worker', async () => {
    const [whole, ...others] = await Promise.all(['whole', 'part', 'bundled'].map(run));
    assert.deepEqual(whole, { same: true, first: whole!.first, warnings: 0 });
    for (const other of others) assert.deepEqual(other, { ...whole, warnings: 1 });
  });

  test('can use threads in a worker of their own', async () => {
    const { first } = await run('whole');
    const text = `
      import { Worker } from 'node:worker_threads';
      const all = [1, 2].map(() => new Promise((resolve, reject) => {
        const worker = new Worker(new URL('./whole.mjs', import.meta.url), { stdout: true });
        let text = '';
        worker.stdout.on('data', (part) => (text += part)).on('end', () => resolve(JSON.parse(text)));
        worker.on('error', reject);
      }));
      console.log(JSON.stringify(await Promise.all(all)));
    `;
    assert.deepEqual(await start('outer', text), [1, 2].map(() => ({ same: true, first, warnings: 0 })));
  });

  test('go on after a worker failed or ended', async () => {
    const text = `
      import { Booster, DMatrix, setWarningHandler } from './trouble/index.ts';
      import { limits, threads, withThreads } from './trouble/threads/pool.ts';
      Object.assign(limits, ${JSON.stringify({ ...smallest, rows: 256 })});
      const warnings = [];
      setWarningHandler((m) => warnings.push(m));
      const pause = (ms) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
      const rows = 60000;
      const x = Float32Array.from({ length: 3 * rows }, (_, i) => Math.sin(i * 7.3));
      const label = Float32Array.from({ length: rows }, (_, i) => 5 * x[3 * i] + x[3 * i + 1]);
      const run = (nthread, rounds) => {
        const matrix = () => new DMatrix({ data: x, shape: [rows, 3] }, { label });
        const [d, other] = [matrix(), matrix()];
        const booster = new Booster({ nthread, maxDepth: 5, subsample: 0.7, colsampleBynode: 0.7, numParallelTree: 2 });
        // Two sets take turns, so that margins of several rounds are added at once.
        let i = 0;
        for (; i < rounds && (nthread === 1 || warnings.length === 0) || i % 12 !== 0; ++i) {
          booster.update(d, i);
          // Workers take a moment to start.
          if (i === 0) pause(200);
          if (i % 4 === 3) booster.predict(other);
        }
        booster.setParams({ nthread: 1 });
        const sum = (p) => p.reduce((a, v) => a + v);
        return { rounds: i, value: [booster.save().length, sum(booster.predict(d)), sum(booster.predict(other)), sum(booster.predict(matrix()))] };
      };
      const several = run(3, 1200);
      const one = run(1, several.rounds);
      const soon = withThreads(3, () => threads(1));
      const { now } = Date;
      Date.now = () => now() + 61_000;
      const later = withThreads(3, () => threads(1));
      console.log(JSON.stringify({ same: JSON.stringify(several.value) === JSON.stringify(one.value), soon, later, warnings }));
    `;
    const troubles: [string, string][] = [
      ['throw', 'One thread does the work: Array buffer allocation failed'],
      ['exit', 'One thread does the work: A worker thread has ended.'],
      ['crash', 'One thread does the work: A worker thread has ended.'],
    ];
    // Each process starts its own team and replacement workers. Run one at a time
    // so independent failures do not need four teams' peak memory at once.
    for (const [TROUBLE, warning] of troubles) {
      for (const [KIND, UNITS] of [['0', '60'], ['3', '20'], ['4', '5'], ['5', '20']] as const) {
        const got = await start('trouble', text, { KIND, UNITS, TROUBLE });
        assert.deepEqual(got, { same: true, soon: 1, later: 3, warnings: [warning] }, `${TROUBLE} in kind ${KIND}`);
      }
    }
  });
});
