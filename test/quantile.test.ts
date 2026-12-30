/** Data that keeps bins in place of values, also from batches. */
import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { datasetOf } from '../src/api/dmatrix.ts';
import { makeBinner } from '../src/data/binned.ts';
import { joinCuts, sketchCutsSorted } from '../src/data/cuts.ts';
import {
  Booster,
  cv,
  DMatrix,
  QuantileDMatrix,
  setWarningHandler,
  train,
  type BatchSource,
  type DataBatch,
  type DenseInput,
  type MatrixInput,
  type Params,
} from '../src/index.ts';
import { argsortStable, introsortIndex } from '../src/math/sort.ts';
import { limits } from '../src/threads/pool.ts';
import { cutAbove, QuantileSketch, Summary } from '../src/tree/quantile.ts';
import { failure, numbers } from './support/data.ts';

interface Table {
  readonly x: Float32Array;
  readonly n: number;
  readonly m: number;
  readonly label: number[];
  readonly weight: number[];
  readonly types: ('c' | 'q')[];
}

/** Columns with few and many values, categories in every third column. */
function table(n: number, missing = 0, seed = 1): Table {
  const next = numbers(seed);
  const m = 6;
  const types = Array.from({ length: m }, (_, f) => (f % 3 === 2 ? ('c' as const) : ('q' as const)));
  const x = new Float32Array(n * m);
  for (let i = 0; i < x.length; ++i) {
    const v = types[i % m] === 'c' ? Math.floor(next() * 9) : i % m === 0 ? Math.round(next() * 4) - 2 : next() * 10 - 5;
    x[i] = next() < missing ? NaN : v;
  }
  const at = (r: number, f: number) => x[r * m + f]! || 0;
  const label = Array.from({ length: n }, (_, r) => at(r, 1) * at(r, 0) + (at(r, 2) % 3) + next());
  return { x, n, m, label, weight: label.map(() => next()), types };
}

const whole = ({ x, n, m }: Table): DenseInput => ({ data: x, shape: [n, m] });

function csr({ x, n, m }: Table, begin = 0, end = n): MatrixInput {
  const [indptr, indices, data]: number[][] = [[0], [], []];
  for (let r = begin; r < end; ++r) {
    for (let f = 0; f < m; ++f) {
      const v = x[r * m + f]!;
      if (v === v) indices!.push(f), data!.push(v);
    }
    indptr!.push(data!.length);
  }
  return { format: 'csr', indptr: indptr!, indices: indices!, data: data!, shape: [end - begin, m] };
}

function* split(t: Table, size: number, sparse = false): Generator<DataBatch> {
  for (let b = 0; b < t.n; b += size) {
    const e = Math.min(t.n, b + size);
    const data = sparse ? csr(t, b, e) : { data: t.x.subarray(b * t.m, e * t.m), shape: [e - b, t.m] as const };
    yield { data, label: t.label.slice(b, e), weight: t.weight.slice(b, e) };
  }
}

const params: Params = { maxDepth: 5, learningRate: 0.4, subsample: 0.8, seed: 3 };

test('quantile batches resolve a partial type map against explicit numeric column names', async () => {
  const data = table(63);
  const featureNames = ['a', 'b', 'c', 'd', 'e', 'f'];
  const options = { featureNames, featureTypes: { c: 'c', f: 'c' } } as const;
  const expected = new QuantileDMatrix(whole(data), { ...options, label: data.label, weight: data.weight });
  assert.deepEqual(expected.featureTypes, ['float', 'float', 'c', 'float', 'float', 'c']);
  for (const sparse of [false, true]) {
    const batches = () => split(data, 13, sparse);
    const actual = await QuantileDMatrix.fromBatches(batches, options);
    const valid = await QuantileDMatrix.fromBatches(batches, { ...options, ref: actual });
    assert.deepEqual(actual.featureTypes, expected.featureTypes);
    assert.deepEqual(outcome(actual, valid), outcome(expected, expected));
  }
});

/** Everything that training on this data and looking at the other says. */
function outcome(dtrain: DMatrix, dvalid: DMatrix, more: Params = {}): string[] {
  const { booster, history } = train({ ...params, ...more }, dtrain, { numBoostRound: 8, evals: { train: dtrain, valid: dvalid } });
  const parts = [booster.predict(dvalid), booster.predictLeaf(dvalid), booster.predictContributions(dvalid)];
  return [booster.save('json'), JSON.stringify(history), ...parts.map((p) => p.join())];
}

/** Texts of the warnings that `work` gives. */
async function warnings(work: () => unknown): Promise<string[]> {
  const out: string[] = [];
  const before = setWarningHandler((text) => out.push(text));
  try {
    await work();
  } finally {
    setWarningHandler(before);
  }
  return out;
}

describe('bins in place of values', () => {
  test('weighted queues preserve the reference ranks and zero signs even for late ties', () => {
    const n = 2048;
    const weights = new Float32Array(n).fill(1);
    // Adding both small weights first gives a different float32 sum.
    weights[300] = 2 ** 24;
    const cases: [number, number][][] = [
      [],
      [[300, -5], [611, -5]],
      [[300, -5], [611, -5], [1200, -5]],
      [[255, 0], [1600, -0]],
    ];
    for (const ties of cases) {
      const values = Float32Array.from({ length: n }, (_, i) => (i * 577) % n + 1);
      for (const [i, value] of ties) {
        values[i] = value;
      }
      const order = Uint32Array.from(values, (_, i) => i);
      introsortIndex(order, values);
      const expected = new Summary();
      expected.setFromSorted(values, weights, order, n);
      const sketch = new QuantileSketch(n, n, false);
      sketch.pushStrided(values, 0, 1, n, weights, 0);
      const actual = sketch.finish(n);
      assert.equal(actual.size, expected.size);
      for (const key of ['value', 'wmin', 'rmin', 'rmax'] as const) {
        assert.deepEqual(actual[key].subarray(0, actual.size), expected[key].subarray(0, expected.size));
      }
    }
  });

  test('radix ordering keeps equal scores in input order in both directions', () => {
    const next = numbers(89);
    const values = Float32Array.from({ length: 4099 }, () => Math.trunc(next() * 128 - 64));
    values.set([-0, 0, Infinity, -Infinity, -0, 0]);
    for (const descending of [false, true]) {
      assert.deepEqual(argsortStable(values, descending), argsortStable(Float64Array.from(values), descending));
    }
  });

  test('unit weights preserve ranks across constant, binary and mixed queues', () => {
    const n = 8193;
    const maxBin = 8;
    const ranks = (sketch: QuantileSketch) => {
      const { size, rmin, rmax, wmin, value } = sketch.finish(maxBin);
      return [rmin, rmax, wmin, value].map((v) => v.subarray(0, size));
    };
    // The first queues have only two values. Later ones need sorting and pruning.
    const binary = (i: number) => i % 7 === 0 ? -5 : 3;
    for (const fn of [() => 4, binary, (i: number) => -binary(i), (i: number) => i < 4096 ? binary(i) : i % 151]) {
      const values = Float32Array.from({ length: n }, (_, i) => fn(i));
      const weighted = new QuantileSketch(n, maxBin, false);
      const sparse = new QuantileSketch(n, maxBin, true);
      const dense = new QuantileSketch(n, maxBin, true);
      for (const v of values) {
        weighted.push(v, 1);
        sparse.push(v, 1);
      }
      for (let at = 0; at < n; at += 501) {
        dense.pushStrided(values, at, 1, Math.min(501, n - at), null, at);
      }
      const expected = ranks(weighted);
      assert.deepEqual(ranks(sparse), expected);
      assert.deepEqual(ranks(dense), expected);
    }
  });

  test('dense bin lookup handles empty slots, clustered cuts and values outside the range', () => {
    const samples = [-1000, -5, -1, 0, 0.001, 0.002, 0.003, 0.004, 1, 5, 1000, NaN];
    const nRow = 300;
    const values = Float32Array.from({ length: nRow }, (_, i) => samples[i % samples.length]!);
    const data = { kind: 'dense' as const, nRow, nCol: 1, nnz: nRow - 25, values };
    for (const column of [[1], [0, 5], [-5, 0, 0.001, 0.002, 0.003, 0.004, 5, 10]]) {
      const cuts = joinCuts([column]);
      const bins = new Uint8Array(nRow);
      makeBinner({ data, cuts, bins, isCat: null, stride: nRow }).assign(0, nRow);
      assert.deepEqual(bins, Uint8Array.from(values, (v) => {
        if (Number.isNaN(v)) {
          return column.length;
        }
        const first = cuts.values.findIndex((cut) => cut > v);
        return first < 0 ? column.length - 1 : first;
      }));
    }
  });

  test('columns that fit in maxBin keep distinct cuts across rows, batches and zero weights', async () => {
    const t: Table = {
      n: 6, m: 5, types: ['q', 'q', 'q', 'q', 'c'],
      label: [1, 2, 3, 4, 5, 6], weight: [1, 2, 0, 1, 0, 3],
      x: Float32Array.of(
        7,  2, NaN, -1, 1,
        1,  2, NaN, -0, 0,
        NaN, 99, 4, NaN, 2,
        4, -3, NaN,  0, 1,
        NaN, NaN, 5, NaN, 0,
        2, NaN, NaN,  3, 0,
      ),
    };
    const options = { maxBin: 4, featureTypes: t.types };
    const expected = {
      ptrs: Uint32Array.of(0, 4, 6, 7, 10, 13),
      values: Float32Array.of(2, 4, 7, cutAbove(7), 2, cutAbove(2), cutAbove(0), -0, 3, cutAbove(3), 0, 1, 2),
      hasCategorical: true,
    };
    for (const sparse of [false, true]) {
      const input = sparse ? csr(t) : whole(t);
      const direct = new QuantileDMatrix(input, { ...options, weight: t.weight });
      const batch = await QuantileDMatrix.fromBatches(() => split(t, 2, sparse), options);
      for (const d of [direct, batch]) {
        assert.deepEqual(datasetOf(d).cuts(4), expected);
      }
      const unweighted = datasetOf(new QuantileDMatrix(input, options)).cuts(4);
      assert.deepEqual(unweighted.values, Float32Array.of(2, 4, 7, cutAbove(7), 2, 99, cutAbove(99), 5, cutAbove(5), -0, 3, cutAbove(3), 0, 1, 2));
    }
  });

  test('empty and singleton columns keep their cuts across layouts and batches', async () => {
    const n = 4097;
    const m = 6;
    const x = new Float32Array(n * m).fill(NaN);
    x[1] = -0;
    x[2] = 9;
    x[3] = 2;
    x[(n - 1) * m + 4] = -3;
    x[(n - 1) * m + 5] = 7;
    const t: Table = {
      x, n, m, label: Array(n).fill(0), weight: Array(n).fill(1), types: ['q', 'q', 'q', 'c', 'q', 'q'],
    };
    t.weight[0] = 0;
    const options = { featureTypes: t.types, weight: t.weight };
    const expected = {
      ptrs: Uint32Array.of(0, 1, 2, 3, 6, 7, 8),
      values: Float32Array.of(cutAbove(0), cutAbove(0), cutAbove(0), 0, 1, 2, cutAbove(-3), cutAbove(7)),
      hasCategorical: true,
    };
    for (const sparse of [false, true]) {
      const input = sparse ? csr(t) : whole(t);
      const batch = await QuantileDMatrix.fromBatches(() => split(t, 4096, sparse), { featureTypes: t.types });
      for (const d of [new DMatrix(input, options), new QuantileDMatrix(input, options), batch]) {
        assert.deepEqual(datasetOf(d).cuts(256), expected);
      }
      const d = datasetOf(new DMatrix(input, options));
      const sorted = sketchCutsSorted(d.sortedColumns(), d.isCat, d.weights!, 256);
      const values = expected.values.slice();
      values[2] = cutAbove(9);
      assert.deepEqual(sorted, { ...expected, values });
    }
  });

  for (const missing of [0, 0.3, 0.9]) {
    test(`models are the same with ${missing * 100}% of the values missing`, async () => {
      const [a, b] = [table(1200, missing), table(300, missing, 2)];
      const options = { label: a.label, weight: a.weight, featureTypes: a.types };
      const dtrain = new DMatrix(whole(a), options);
      const expected = outcome(dtrain, new DMatrix(whole(b), { label: b.label, featureTypes: b.types }));
      const { featureTypes } = options;
      const all = {
        whole: new QuantileDMatrix(whole(a), options),
        'sparse input': new QuantileDMatrix(csr(a), options),
        batches: await QuantileDMatrix.fromBatches([...split(a, 500)], { featureTypes }),
        'many batches': await QuantileDMatrix.fromBatches(() => split(a, 7), { featureTypes }),
        'sparse batches': await QuantileDMatrix.fromBatches(() => split(a, 333, true), { featureTypes }),
      };
      for (const [name, own] of Object.entries(all)) {
        assert.deepEqual([own.numRows, own.numCols, own.numPresent], [1200, 6, dtrain.numPresent], name);
        const valid = new QuantileDMatrix(whole(b), { label: b.label, ref: own });
        const inBatches = await QuantileDMatrix.fromBatches(() => split(b, 100), { ref: dtrain });
        inBatches.set({ weight: null });
        assert.deepEqual(outcome(own, valid), expected, name);
        assert.deepEqual(outcome(own, inBatches), expected, name);
      }
    });
  }

  test('`maxBin` belongs to the data', () => {
    const t = table(400);
    const options = { label: t.label, featureTypes: t.types };
    const d = new QuantileDMatrix(whole(t), { ...options, maxBin: 16 });
    assert.equal(d.maxBin, 16);
    assert.equal(new QuantileDMatrix(whole(t), options).maxBin, 256);
    const plain = new DMatrix(whole(t), options);
    assert.deepEqual(outcome(d, plain, { maxBin: 16 }), outcome(plain, plain, { maxBin: 16 }));
    assert.throws(() => train({}, d), failure('ERR_INVALID_PARAMETER', /made with `maxBin: 16`, now `maxBin` is 256/));
    assert.equal(new QuantileDMatrix(whole(t), { ref: d }).maxBin, 16);
    assert.throws(() => new QuantileDMatrix(whole(t), { ref: d, maxBin: 32 }), failure('ERR_INVALID_PARAMETER', /made with `maxBin: 16`, now `maxBin` is 32/));
    assert.throws(() => new QuantileDMatrix(whole(t), { maxBin: 1 }), failure('ERR_INVALID_PARAMETER', /maxBin/));
    for (const nthread of [1.5, 'four' as never]) {
      assert.throws(() => new QuantileDMatrix(whole(t), { nthread }), failure('ERR_INVALID_PARAMETER', /`nthread` expects an integer/));
    }
  });

  test('other tree methods want the values', () => {
    const t = table(100);
    const d = new QuantileDMatrix(whole(t), { label: t.label });
    for (const p of [{ treeMethod: 'approx' }, { treeMethod: 'exact' }, { booster: 'gblinear' }] as const) {
      assert.throws(() => train(p, d), failure('ERR_UNSUPPORTED', /holds the bins of the `hist` tree method. Use a `DMatrix`/));
    }
    const { booster } = train({ booster: 'gblinear' }, new DMatrix(whole(t), { label: t.label }), { numBoostRound: 2 });
    assert.throws(() => booster.predict(d), failure('ERR_UNSUPPORTED', /Use a `DMatrix`/));
    assert.throws(() => booster.predictContributions(d), failure('ERR_UNSUPPORTED', /Use a `DMatrix`/));
  });

  test('rows and labels can change', () => {
    for (const missing of [0, 0.3, 0.75, 0.9]) {
      const t = table(600, missing);
      const options = { label: t.label, featureTypes: t.types };
      const d = new QuantileDMatrix(whole(t), options);
      const rows = Array.from({ length: 300 }, (_, i) => (i * 7) % 600);
      const plain = new DMatrix(whole(t), options);
      const part = d.slice(rows);
      const { booster } = train(params, d, { numBoostRound: 5 });
      assert.equal(part.numPresent, plain.slice(rows).numPresent);
      assert.deepEqual(part.label, plain.slice(rows).label);
      assert.deepEqual([...booster.predict(part)], [...booster.predict(plain.slice(rows))]);
      // Few values call for another layout, and many as well.
      const count = (r: number) => t.x.subarray(r * t.m, (r + 1) * t.m).filter((v) => v === v).length;
      for (const suits of [(n: number) => n < 2, (n: number) => n > 1]) {
        const some = rows.filter((r) => suits(count(r)));
        assert.equal(d.slice(some).numPresent, plain.slice(some).numPresent);
        assert.deepEqual([...booster.predict(d.slice(some))], [...booster.predict(plain.slice(some))]);
        if (some.length === 0) continue;
        // Training on the rows of a part, taken at once or in two steps.
        const at = d.slice([...some, 0, 1, 2]).slice(some.map((_, i) => i));
        const saved = [d.slice(some), at].map((m) => train(params, m, { numBoostRound: 2 }).booster.save('json'));
        assert.equal(saved[0], saved[1]);
      }
      const label = t.label.map((v) => -v);
      plain.set({ label });
      assert.deepEqual(outcome(d.set({ label }), plain), outcome(plain, plain));
    }
  });

  test('sparse predictions clear old values across full and partial blocks', () => {
    const width = 256;
    const n = 2 * 256 + 13;
    const indices: number[] = [];
    const data: number[] = [];
    const indptr = [0];
    const dense = new Float32Array(n * width).fill(NaN);
    const label = Array.from({ length: n }, (_, r) => {
      const f = (r + Math.floor(r / 256)) % 4;
      if (f !== 3) {
        indices.push(f);
        data.push(r % 7);
        dense[r * width + f] = r % 7;
      }
      indptr.push(indices.length);
      return f;
    });
    const sparse = { format: 'csr', indptr, indices, data, shape: [n, width] } as const;
    const plain = new DMatrix(sparse, { label });
    const quantized = new QuantileDMatrix(sparse, { label });
    const { booster } = train({ nthread: 1, maxDepth: 3 }, quantized, { numBoostRound: 4 });
    const expected = new DMatrix({ data: dense, shape: sparse.shape });
    assert.equal(new Set(booster.predict(expected)).size, 4);
    for (const matrix of [plain, quantized]) {
      assert.deepEqual(booster.predict(matrix), booster.predict(expected));
      assert.deepEqual(booster.predictLeaf(matrix), booster.predictLeaf(expected));
    }
  });

  test('rows of sparse data stay sparse', () => {
    const next = numbers(8);
    const width = 40;
    const rows = Array.from({ length: 5000 }, (_, r) =>
      Array.from({ length: r % 50 === 0 ? width : 3 }, (_, i) => (r % 50 === 0 ? i : Math.floor(next() * 13) + 13 * i)));
    const indices = rows.flat();
    const data = indices.map((f) => (f % 7 === 3 ? Math.floor(next() * 5) : next()));
    const indptr = [0];
    for (const r of rows) indptr.push(indptr[indptr.length - 1]! + r.length);
    const sparse = { format: 'csr', indptr, indices, data, shape: [rows.length, width] } as const;
    const featureTypes = Array.from({ length: width }, (_, f) => (f % 7 === 3 ? ('c' as const) : ('q' as const)));
    const options = { label: rows.map((_, r) => data[indptr[r]!]! + next()), featureTypes };
    const [plain, own] = [new DMatrix(sparse, options), new QuantileDMatrix(sparse, options)];
    const { booster } = train(params, own, { numBoostRound: 5 });
    const full = Array.from({ length: 100 }, (_, i) => 50 * i);
    for (const pick of [full, Array.from({ length: 4900 }, (_, i) => 4999 - i), [7, 7, 3], []]) {
      const [a, b] = [own.slice(pick), plain.slice(pick)];
      assert.ok(a instanceof QuantileDMatrix);
      assert.deepEqual([a.numRows, a.numPresent, a.maxBin], [b.numRows, b.numPresent, 256]);
      assert.deepEqual([...booster.predict(a)], [...booster.predict(b)]);
    }
  });

  test('sparse records with other categories than the model', () => {
    const width = 30;
    const make = (n: number, names: readonly string[]) =>
      Array.from({ length: n }, (_, r) => Object.fromEntries(Array.from({ length: width }, (_, f) =>
        [`k${f}`, r === 0 || (r + f) % 10 === 0 ? (f === 4 ? r / 9 : names[(r * 7 + f) % names.length]!) : null])));
    const [a, b] = [make(200, ['b', 'd', 'f']), make(80, ['f', 'a', 'd', 'x'])];
    const { booster } = train({ minChildWeight: 0 }, new DMatrix(a, { label: a.map((_, i) => i % 5) }), { numBoostRound: 5 });
    const options = { unknownCategories: 'missing', label: b.map((_, i) => i % 3) } as const;
    const [own, plain] = [new QuantileDMatrix(b, options), new DMatrix(b, options)];
    assert.deepEqual([...booster.predict(own)], [...booster.predict(plain)]);
    const more = [own, plain].map((d) => train({ minChildWeight: 0 }, d, { numBoostRound: 5, xgbModel: booster }).booster.save('json'));
    assert.equal(more[0], more[1]);
  });

  test('several threads make the same bins', () => {
    const t = table(3000, 0.1);
    const usual = { ...limits };
    Object.assign(limits, { kernel: 1, threads: 0, loop: 1, rows: 16, prepare: 0, most: 3 });
    try {
      const options = { label: t.label, weight: t.weight, featureTypes: t.types };
      const [one, three] = [1, 3].map((nthread) => new QuantileDMatrix(whole(t), { ...options, nthread }));
      assert.deepEqual(outcome(three!, one!, { nthread: 1 }), outcome(one!, one!, { nthread: 1 }));
      const drop = ([, ...rest]: string[]) => rest;
      assert.deepEqual(drop(outcome(three!, three!, { nthread: 3 })), drop(outcome(one!, one!, { nthread: 1 })));
    } finally {
      Object.assign(limits, usual);
    }
  });

  test('cross-validation shares the bins', () => {
    const t = table(300);
    const d = new QuantileDMatrix(whole(t), { label: t.label, featureTypes: t.types });
    const [first, second] = [Array.from({ length: 150 }, (_, i) => i), Array.from({ length: 150 }, (_, i) => 150 + i)];
    const history = cv(params, d, { numBoostRound: 3, folds: [{ train: first, test: second }] });
    const { history: own } = train(params, d.slice(first), { numBoostRound: 3, evals: { test: d.slice(second) } });
    assert.deepEqual(history['test']!['rmse']!.mean, own['test']!['rmse']);
  });
});

describe('validation data', () => {
  test('has bins for values and categories that training lacks', async () => {
    const x = Array.from({ length: 60 }, (_, i) => [i % 3, i < 50 ? (i % 7) - 3 : null]);
    const label = x.map(([a, b]) => (a === 2 ? 5 : 0) + (b ?? 9));
    const options = { label, featureTypes: ['c', 'q'] } as const;
    const dtrain = new DMatrix(x, options);
    const { booster } = train({ minChildWeight: 0, maxDepth: 6, lambda: 0 }, dtrain, { numBoostRound: 10 });
    const last = Math.fround(3 + Math.fround(3 + Math.fround(1e-5)));
    const other = [[7, 1000], [3, 6.9], [2, 7.1], [1, -50], [null, 4], [100, null], [1, last], [0, last - 1e-6]];
    const expected = [...booster.predict(new DMatrix(other, { featureTypes: ['c', 'q'] }))];
    const ref = new QuantileDMatrix(x, options);
    for (const own of [dtrain, ref]) {
      assert.deepEqual([...booster.predict(new QuantileDMatrix(other, { ref: own }))], expected);
      const batches = other.map((row) => ({ data: [row] }));
      assert.deepEqual([...booster.predict(await QuantileDMatrix.fromBatches(batches, { ref: own }))], expected);
      for (const v of [last, last - 1e-6]) {
        assert.deepEqual([...booster.predict(new QuantileDMatrix([[1, v]], { ref: own }))], [...booster.predict([[1, v]])]);
      }
      const absent = new QuantileDMatrix([[null, 2], [null, 1]], { ref: own });
      assert.deepEqual([...booster.predict(absent)], [...booster.predict([[null, 2], [null, 1]])]);
    }
  });

  test('keeps the codes of training data without category names', () => {
    const names = { featureNames: ['k'], featureTypes: ['c'] } as const;
    const dtrain = new QuantileDMatrix([[0], [5], [2], [5]], { label: [1, 2, 3, 2], ...names });
    const { booster } = train({ minChildWeight: 0, lambda: 0 }, dtrain, { numBoostRound: 5 });
    const columns = { k: [5, 2] };
    assert.deepEqual([...booster.predict(new QuantileDMatrix({ columns }, { ref: dtrain }))], [...booster.predict([[5], [2]])]);
  });

  test('takes names, types and categories from the training data', async () => {
    const rows = ['Hue', 'Hanoi', 'Hue', 'Saigon'].map((city, i) => ({ city, size: i }));
    const dtrain = new QuantileDMatrix(rows, { label: [1, 2, 3, 4] });
    assert.deepEqual(dtrain.categories, [['Hanoi', 'Hue', 'Saigon'], null]);
    const { booster } = train({ minChildWeight: 0 }, dtrain, { numBoostRound: 3 });
    const other = [{ size: 3, city: 'Saigon' }, { size: 1, city: 'Hue' }];
    const expected = [...booster.predict(other)];
    const valid = [new QuantileDMatrix(other, { ref: dtrain }), await QuantileDMatrix.fromBatches(() => other.map((r) => ({ data: [r] })), { ref: dtrain })];
    for (const d of valid) {
      assert.deepEqual([d.featureNames, d.featureTypes, d.categories], [dtrain.featureNames, dtrain.featureTypes, dtrain.categories]);
      assert.deepEqual([...booster.predict(d)], expected);
    }
    const unknown = [{ city: 'Hoi An', size: 1 }];
    assert.throws(() => new QuantileDMatrix(unknown, { ref: dtrain }), failure('ERR_FEATURE_MISMATCH', /"city" contains the category "Hoi An"/));
    const lenient = new QuantileDMatrix(unknown, { ref: dtrain, unknownCategories: 'missing' });
    assert.equal(lenient.numPresent, 1);
  });

  test('recodes its categories for a model', () => {
    const [a, b] = [['x', 'z', 'x', 'z'], ['y', 'z', 'x', 'y']].map((v) => ({ columns: { v } }));
    const { booster } = train({ minChildWeight: 0, lambda: 0 }, new DMatrix(b!, { label: [1, 2, 3, 1] }), { numBoostRound: 3 });
    assert.deepEqual([...booster.predict(new QuantileDMatrix(a!))], [...booster.predict(a!)]);
    const more = [DMatrix, QuantileDMatrix].map((Matrix) => {
      const data = new Matrix({ columns: { v: ['z', null, 'y', 'z'] } }, { label: [4, 1, 0, 4] });
      return train({ minChildWeight: 0, lambda: 0 }, data, { numBoostRound: 2, xgbModel: booster }).booster.save('json');
    });
    assert.equal(more[0], more[1]);
  });

  test('may have new categories', async () => {
    const { booster } = train({ minChildWeight: 0 }, new DMatrix([{ v: 'x' }, { v: 'y' }], { label: [1, 2] }), { numBoostRound: 3 });
    const batches = [{ data: [{ v: 'y' }] }, { data: [{ v: 'new' }] }];
    const strict = await QuantileDMatrix.fromBatches(batches);
    assert.throws(() => booster.predict(strict), failure('ERR_FEATURE_MISMATCH', /contains the category "new"/));
    const lenient = await QuantileDMatrix.fromBatches(batches, { unknownCategories: 'missing' });
    assert.deepEqual([...booster.predict(lenient)], [...booster.predict([{ v: 'y' }, { v: null }])]);
  });

  test('may have the first values of a categorical column', () => {
    const featureTypes = { k: 'c' } as const;
    const dtrain = new QuantileDMatrix([{ a: 1, k: null, city: 'b' }, { a: 2, k: null, city: 'c' }], { label: [1, 2], featureTypes });
    const { booster } = train({ minChildWeight: 0 }, dtrain, { numBoostRound: 2 });
    const saved = [booster, Booster.load(booster.save('json'))];
    for (const k of [7, 'x']) {
      const row = [{ a: 1, k, city: 'c' }];
      const lenient = { featureTypes, unknownCategories: 'missing' } as const;
      assert.equal(new QuantileDMatrix(row, { ref: dtrain, unknownCategories: 'missing' }).numPresent, 2);
      assert.throws(() => new QuantileDMatrix(row, { ref: dtrain }), failure('ERR_FEATURE_MISMATCH', /"k" contains the category/));
      for (const b of saved) assert.deepEqual([...b.predict(new DMatrix(row, lenient))], [...b.predict([{ a: 1, k: null, city: 'c' }])]);
    }
    const codes = train({}, new DMatrix([{ k: 5, city: 'b' }, { k: 9, city: 'c' }], { label: [1, 2], featureTypes }), { numBoostRound: 1 }).booster;
    assert.equal(codes.predict(new DMatrix([{ k: null, city: 'c' }], { featureTypes })).length, 1);
  });

  test('that does not match is refused', () => {
    const dtrain = new QuantileDMatrix({ columns: { a: [1, 2], b: ['x', 'y'] } }, { label: [1, 2] });
    const data = { columns: { a: [1], b: ['x'] } };
    const wrong = (options: object, message: RegExp) =>
      assert.throws(() => new QuantileDMatrix(data, { ref: dtrain, ...options }), failure('ERR_FEATURE_MISMATCH', message));
    wrong({ featureNames: ['b', 'a'] }, /`featureNames` and `ref` differ. `ref` has the names a, b/);
    wrong({ featureTypes: { a: 'c' } }, /`featureTypes` and `ref` differ. Column a holds numbers/);
    wrong({ featureTypes: ['q', 'q'] }, /`featureTypes` and `ref` differ. Column b holds categories/);
    const invalid = (options: object, message: RegExp) =>
      assert.throws(() => new QuantileDMatrix(data, { ref: dtrain, ...options }), failure('ERR_INVALID_DATA', message));
    invalid({ featureTypes: { c: 'q' } }, /`featureTypes` names the unknown column "c"/);
    invalid({ featureTypes: { a: 'number' } }, /Unknown feature type "number"/);
    invalid({ featureTypes: ['q'] }, /Expected 2 feature types, received 1/);
    invalid({ featureTypes: 'q' }, /Feature types are an array, or an object/);
    invalid({ featureNames: 'ab' }, /Feature names are an array of strings, received string/);
    assert.equal(new QuantileDMatrix(data, { ref: dtrain, featureNames: ['a', 'b'], featureTypes: { b: 'c' } }).numRows, 1);
    assert.throws(() => new QuantileDMatrix([[1]], { ref: dtrain }), failure('ERR_FEATURE_MISMATCH', /Expected 2 columns, received 1/));
    const unnamed = new QuantileDMatrix([[1, 2]]);
    assert.throws(() => new QuantileDMatrix(data, { ref: unnamed }), failure('ERR_FEATURE_MISMATCH', /the training data has none/));
    assert.throws(() => new QuantileDMatrix(data, { ref: data as never }), failure('ERR_INVALID_PARAMETER', /`ref` is the `DMatrix` or `QuantileDMatrix`/));
  });

  test('with bins of its own gives a notice', async () => {
    const [a, b] = [table(300), table(200, 0, 5)];
    const dtrain = new QuantileDMatrix(whole(a), { label: a.label });
    const run = (dvalid: DMatrix) => () => train(params, dtrain, { numBoostRound: 4, evals: { dvalid } });
    assert.deepEqual(await warnings(run(new QuantileDMatrix(whole(b), { label: b.label, ref: dtrain }))), []);
    assert.deepEqual(await warnings(run(dtrain.slice([1, 2, 3]))), []);
    const texts = await warnings(run(new QuantileDMatrix(whole(b), { label: b.label })));
    assert.equal(texts.length, 1);
    assert.match(texts[0]!, /`maxBin: 256` differ .* are approximate. Pass the training data as `ref` together with the `maxBin` of the model/);
    const empty = Array.from({ length: 6 }, () => null);
    assert.deepEqual(await warnings(run(new QuantileDMatrix([empty], { label: [0] }))), []);
  });
});

describe('batches', () => {
  const t = table(90);
  const expected = new QuantileDMatrix(whole(t), { label: t.label, weight: t.weight });
  const same = (d: DMatrix) => {
    assert.deepEqual([d.numRows, d.label, d.weight], [expected.numRows, expected.label, expected.weight]);
    assert.deepEqual(outcome(d, expected), outcome(expected, expected));
  };

  test('come from all kinds of sources', async () => {
    let started = 0;
    const later = async function* (): AsyncGenerator<DataBatch> {
      ++started;
      for (const batch of split(t, 40)) {
        await new Promise((done) => setTimeout(done, 1));
        yield batch;
      }
    };
    /** Fills the same arrays again and again. */
    const recycled = function* (): Generator<DataBatch> {
      const data = new Float32Array(30 * t.m);
      const [label, weight] = [new Float32Array(30), new Float32Array(30)];
      for (const batch of split(t, 30)) {
        data.set((batch.data as DenseInput).data as Float32Array);
        label.set(batch.label as number[]);
        weight.set(batch.weight as number[]);
        yield { data: { data, shape: [30, t.m] }, label, weight };
      }
    };
    const sources: BatchSource[] = [
      [...split(t, 40)],
      [...split(t, 40)].map((b) => Promise.resolve(b)),
      new Set(split(t, 40)),
      { [Symbol.asyncIterator]: later },
      later,
      async () => [...split(t, 40)],
      recycled,
      () => [{ data: [] }, ...split(t, 50), { data: { data: [], shape: [0, t.m] } }],
    ];
    for (const s of sources) same(await QuantileDMatrix.fromBatches(s));
    assert.equal(started, 6);
    await QuantileDMatrix.fromBatches(later, { ref: expected });
    assert.equal(started, 8);
  });

  test('of records and columns are put together', async () => {
    const rows = [{ a: 1, city: 'b' }, { a: 2, city: 'a' }, { a: 3 }, { a: 4, open: true }, { a: 5.5, city: 'c', open: false }];
    const d = new DMatrix(rows as Record<string, unknown>[] as MatrixInput, { label: [1, 2, 3, 4, 5] });
    const batches = [rows.slice(0, 2), rows.slice(2, 3), rows.slice(3)].map((own, i) => ({ data: own as MatrixInput, label: [[1, 2], [3], [4, 5]][i]! }));
    const b = await QuantileDMatrix.fromBatches(batches);
    assert.deepEqual([b.featureNames, b.featureTypes, b.categories], [d.featureNames, d.featureTypes, d.categories]);
    assert.deepEqual(outcome(b, d, { minChildWeight: 0 }), outcome(d, d, { minChildWeight: 0 }));

    const columns = await QuantileDMatrix.fromBatches([
      { data: { columns: { a: Int32Array.of(1, 2), k: ['z', null] } } },
      { data: { columns: { k: ['y', 'z'], a: [0.5, null] } } },
    ]);
    assert.deepEqual([columns.featureNames, columns.featureTypes, columns.numPresent], [['a', 'k'], ['float', 'c'], 6]);
    assert.deepEqual(columns.categories, [null, ['y', 'z']]);

    const picked = await QuantileDMatrix.fromBatches(batches, { featureNames: ['open', 'a'], featureTypes: { a: 'int' }, featureWeights: [1, 2] });
    assert.deepEqual([picked.featureNames, picked.featureTypes, picked.featureWeights], [['open', 'a'], ['i', 'int'], Float32Array.of(1, 2)]);
    const codes = await QuantileDMatrix.fromBatches([[7, 3], [100, 3]].map((k) => ({ data: { columns: { k } } })), { featureTypes: ['c'] });
    assert.deepEqual(codes.categories, [[3, 7, 100]]);
  });

  test('have weights by query', async () => {
    const own = table(120, 0, 3);
    const label = own.label.map((v) => Math.abs(Math.round(v)) % 4);
    const group = [50, 10, 40, 20];
    const weight = [0.1, 3, 0.5, 9];
    const all = { label, group, weight };
    const sizes = [[0, 60], [60, 100], [100, 120]] as const;
    const batches = sizes.map(([b, e], i) => ({
      data: { data: own.x.subarray(b * own.m, e * own.m), shape: [e - b, own.m] as const },
      label: label.slice(b, e),
      group: [[50, 10], [40], [20]][i]!,
      weight: [[0.1, 3], [0.5], [9]][i]!,
    }));
    const plain = new DMatrix(whole(own), all);
    const small = { maxBin: 8 };
    const ranking = { ...small, objective: 'rank:pairwise' } as const;
    const want = outcome(plain, plain, ranking);
    assert.deepEqual(outcome(new QuantileDMatrix(whole(own), { ...all, ...small }), plain, ranking), want);
    assert.deepEqual(outcome(await QuantileDMatrix.fromBatches(batches, small), plain, ranking), want);
  });

  test('have weights by query when there are as many queries as rows', async () => {
    const x = [[1], [2], [3], [4], [5], [6]];
    const label = [0, 1, 0, 1, 0, 1];
    const weight = [1, 9, 1, 9, 5, 0];
    const group = [2, 0, 2, 0, 2, 0];
    const batches = [0, 2, 4].map((b) => ({ data: x.slice(b, b + 2), label: label.slice(b, b + 2), group: [2, 0], weight: weight.slice(b, b + 2) }));
    const own = [await QuantileDMatrix.fromBatches(batches, { maxBin: 2 }), new QuantileDMatrix(x, { label, group, weight, maxBin: 2 })];
    for (const d of own) assert.deepEqual([...datasetOf(d).cuts(2).values].slice(0, 1), [5]);
    // XGBoost takes them for weights of rows in a `DMatrix`.
    assert.equal(datasetOf(new DMatrix(x, { label, group, weight })).cuts(2).values[0], 4);
  });

  test('leave time for other training', async () => {
    const slow = async function* (): AsyncGenerator<DataBatch> {
      for (const batch of split(t, 20)) {
        await new Promise((done) => setTimeout(done, 1));
        yield batch;
      }
    };
    const work = [QuantileDMatrix.fromBatches(slow), QuantileDMatrix.fromBatches(slow, { ref: expected })];
    for (let i = 0; i < 5; ++i) {
      outcome(expected, expected, { seed: i });
      await new Promise((done) => setTimeout(done, 2));
    }
    for (const d of await Promise.all(work)) same(d);
  });

  test('are the same every time', async () => {
    const rows = Array.from({ length: 30 }, (_, i) => i);
    /** Another order at every pass, or from the pass `from` on. */
    const shuffled = (step: number, from = 1) => {
      let pass = 0;
      return () => {
        const own = ++pass < from ? rows : rows.map((r) => (r * step ** (pass - from + 1)) % 30);
        return [{ data: own.map((r) => [r, null]), label: own }];
      };
    };
    const other = failure('ERR_INVALID_DATA', /^Batch 0: It has (other values|another `label`.*) than before\. .* in the same order/);
    const ref = new DMatrix(rows.map((r) => [r, null]));
    for (const options of [{}, { ref }]) {
      await assert.rejects(QuantileDMatrix.fromBatches(shuffled(7), options), other);
      await assert.rejects(QuantileDMatrix.fromBatches(shuffled(7, 2), options), other);
    }
    await assert.rejects(QuantileDMatrix.fromBatches(shuffled(7, 3)), other);
    let pass = 0;
    const values = () => [{ data: [[++pass], [2]] }];
    await assert.rejects(QuantileDMatrix.fromBatches(values), other);
    await assert.rejects(QuantileDMatrix.fromBatches(values, { ref: new DMatrix([[1]]) }), other);
    const labels = () => [{ data: [[1], [2]], label: [++pass, 2] }];
    await assert.rejects(QuantileDMatrix.fromBatches(labels), failure('ERR_INVALID_DATA', /^Batch 0: It has another `label`, `weight` or the like/));
    const [first, blanks] = [pass + 1, () => [{ data: [[1, ++pass === first ? null : 2]] }]];
    await assert.rejects(QuantileDMatrix.fromBatches(blanks), failure('ERR_INVALID_DATA', /1 rows with 2 values now and had 1 rows with 1 values before/));
    const columns = () => [{ data: { format: 'csr', indptr: [0, 1], indices: [++pass % 2], data: [1], shape: [1, 40] } as const }];
    await assert.rejects(QuantileDMatrix.fromBatches(columns), other);
    // Kinds of NaN make no difference.
    const bits = Uint32Array.of(0x7fc00000, 0x3f800000);
    const blank = () => [{ data: { data: new Float32Array(bits.map((b, i) => (i === 0 ? b + ++pass : b)).buffer), shape: [2, 1] as const } }];
    assert.equal((await QuantileDMatrix.fromBatches(blank)).numPresent, 1);
  });

  test('may be as small as one row', async () => {
    const one = await QuantileDMatrix.fromBatches(() => split(t, 1));
    same(one);
  });

  test('keep the sign of zeros', async () => {
    const x = Array.from({ length: 64 }, (_, i) => [i < 9 ? -0 : [0, 1, -1, 0][i % 4]!]);
    const label = x.map(([v]) => v!);
    const batches = [0, 32].map((b) => ({ data: x.slice(b, b + 32), label: label.slice(b, b + 32) }));
    const plain = new DMatrix(x, { label });
    for (const maxBin of [2, 3, 256]) {
      const own = await QuantileDMatrix.fromBatches(batches, { maxBin });
      assert.deepEqual(outcome(own, plain, { maxBin }), outcome(plain, plain, { maxBin }));
    }
  });

  test('tell once about numbers in text', async () => {
    const batches = [['1', '2'], ['3', '']].map((v) => ({ data: { columns: { v } } }));
    const texts = await warnings(() => QuantileDMatrix.fromBatches(batches));
    assert.equal(texts.length, 1);
    assert.match(texts[0]!, /"v" holds numbers as text/);
    assert.deepEqual(await warnings(() => QuantileDMatrix.fromBatches([...batches, { data: { columns: { v: ['x'] } } }])), []);
  });

  test('keep all information about their rows', async () => {
    const data = [[1], [2]];
    const info = { label: [[1, 2], [3, 4]], baseMargin: [5, 6, 7, 8], labelLowerBound: [1, 2], labelUpperBound: [3, Infinity] };
    const d = await QuantileDMatrix.fromBatches([{ data, ...info, group: [2], weight: [3] }, { data, ...info, group: [1, 1], weight: [4, 5] }]);
    assert.equal(d.numTargets, 2);
    assert.deepEqual([...d.label!], [1, 2, 3, 4, 1, 2, 3, 4]);
    assert.deepEqual([...d.baseMargin!], [5, 6, 7, 8, 5, 6, 7, 8]);
    assert.deepEqual([[...d.group!], [...d.weight!]], [[2, 1, 1], [3, 4, 5]]);
    assert.deepEqual([[...d.labelLowerBound!], [...d.labelUpperBound!]], [[1, 2, 1, 2], [3, Infinity, 3, Infinity]]);
  });

  test('may divide a query', async () => {
    const data = [[1], [2], [3]];
    const d = await QuantileDMatrix.fromBatches([{ data, qid: [1, 1, 2] }, { data, qid: [2, 2, 2] }, { data, qid: [2, 5, 6] }]);
    assert.deepEqual([...d.group!], [2, 5, 1, 1]);
    const big = await QuantileDMatrix.fromBatches([{ data, qid: [1n, 1n, 2n], weight: [1, 2] }, { data, qid: [3n, 3n, 3n], weight: [3] }]);
    assert.deepEqual([...big.group!], [2, 1, 3]);
  });

  test('mistakes are explained', async () => {
    const data = [[1, 2]];
    const named = { columns: { a: [1] } };
    const generator = split(t, 40);
    const cases: [BatchSource | unknown, RegExp][] = [
      [[], /no rows/],
      [5, /Batches come from an array or from a function that returns a generator, received 5/],
      [generator, /Pass a function that starts it anew/],
      [() => generator, /^0 of 3 batches came at the second time/],
      [[{ data }, { data: [[1]] }], /^Batch 1: It has 1 columns, the batches before have 2/],
      [[{ data }, { data: named }], /^Batch 1: It has names for its columns/],
      [[{ data: named }, { data }], /^Batch 1: It has no names for its columns/],
      [[{ data: named }, { data: { columns: { a: [1], b: [2] } } }], /^Batch 1: It has the column "b", which the batches before lack/],
      [[{ data: named }, { data: { columns: { b: [2] } } }], /^Batch 1: .*b/],
      [[{ data: named }, { data: { columns: { a: ['x'] } } }], /^Batch 1: Column "a" mixes strings with other values/],
      [[{ data: { columns: { c: ['x'] } } }, { data: { columns: { c: [1] } } }], /^Batch 1: Column "c" mixes strings/],
      [[data], /^Batch 0: A batch is an object such as `{ data, label }`, received \[\[1,2\]\]/],
      [[undefined], /^Batch 0: A batch is an object/],
      [() => undefined, /Batches come from an array or from a function that returns a generator, received undefined/],
      [[{ data, label: [1] }, { data }], /^Batch 1: It has no `label`, unlike the batches before/],
      [[{ data }, { data, weight: [1] }], /^Batch 1: It has a `weight`, unlike the batches before/],
      [[{ data, label: [1] }, { data, label: [[1, 2]] }], /^Batch 1: `label` has 2 values per row, in the batches before it has 1/],
      [[{ data, label: [1, 2] }], /^Batch 0: `label` needs one entry/],
      [[{ data, qid: [2] }, { data, qid: [1] }], /^Batch 1: `qid` must be in ascending order over all batches/],
      [[{ data, qid: [2], weight: [1] }, { data, qid: [2], weight: [1] }], /^Batch 1: Query 2 goes on from the batch before/],
      [[{ data, labels: [1] }], /labels/],
    ];
    const records = [{ data: [{ a: 1 }] }, { data: [{ b: 2 }, { a: 3 }] }];
    const lacks = failure('ERR_FEATURE_MISMATCH', /The data lacks the features "c"/);
    assert.equal((await QuantileDMatrix.fromBatches(records, { featureNames: ['a', 'b'] })).numPresent, 3);
    await assert.rejects(QuantileDMatrix.fromBatches(records, { featureNames: ['a', 'c'] }), lacks);
    await assert.rejects(QuantileDMatrix.fromBatches(records, { ref: new DMatrix([{ a: 1, c: 2 }]) }), lacks);
    await assert.rejects(QuantileDMatrix.fromBatches(records, { featureTypes: { c: 'q' } }), failure('ERR_INVALID_DATA', /names the unknown column "c"/));
    for (const [source, message] of cases) {
      await assert.rejects(QuantileDMatrix.fromBatches(source as BatchSource), (e: Error) => {
        assert.equal(e.name, 'XGBoostError');
        assert.match(e.message, message);
        return true;
      });
    }
    let n = 0;
    await assert.rejects(
      QuantileDMatrix.fromBatches(() => [{ data: [[++n, 1]] }, ...(n === 1 ? [] : [{ data }])]),
      failure('ERR_INVALID_DATA', /Batch 1: It has 1 rows with 2 values now and had no rows before/),
    );
    const mixed = [['x'], [1]].map((c) => ({ data: { columns: { c } } }));
    await assert.rejects(QuantileDMatrix.fromBatches(mixed, { featureTypes: ['c'] }), failure('ERR_INVALID_DATA', /Batch 1: Column "c" mixes strings/));
    await assert.rejects(QuantileDMatrix.fromBatches([{ data }], { featureTypes: { a: 'q' } }), failure('ERR_INVALID_DATA', /Feature types by name need named columns/));
    await assert.rejects(QuantileDMatrix.fromBatches([{ data }], { label: [1] } as never), failure('ERR_INVALID_PARAMETER', /label/));
    await assert.rejects(QuantileDMatrix.fromBatches([{ data }], { featureWeights: [1] }), failure('ERR_INVALID_DATA', /featureWeights/));
    const broken = async function* (): AsyncGenerator<DataBatch> {
      yield { data };
      throw new RangeError('disk');
    };
    await assert.rejects(QuantileDMatrix.fromBatches(broken), new RangeError('disk'));
  });
});
