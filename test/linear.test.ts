/** All layouts of the columns for linear models have to agree in every bit with sums taken from the rows. */
import assert from 'node:assert/strict';
import { after, before, describe, test } from 'node:test';
import { linearColumns, type LinearColumns } from '../src/data/linear.ts';
import { countPresent, toRows, type DenseMatrix, type FeatureMatrix } from '../src/data/matrix.ts';
import { Booster, DMatrix, type Params } from '../src/index.ts';
import { limits } from '../src/threads/pool.ts';
import { numbers } from './support/data.ts';

const f32 = Math.fround;
const scope = globalThis as { WebAssembly?: unknown };
const { kernel } = limits;
before(() => void (limits.kernel = 1));
after(() => void (limits.kernel = kernel));

function without<T>(run: () => T): T {
  const saved = scope.WebAssembly;
  scope.WebAssembly = undefined;
  try {
    return run();
  } finally {
    scope.WebAssembly = saved;
  }
}

function table(nRow: number, nCol: number, missing: number): DenseMatrix {
  const next = numbers(nRow + nCol);
  // With missing values, the second of several columns has none at all.
  const cell = (_: unknown, i: number): number => (next() < missing || (missing > 0 && nCol > 3 && i % nCol === 1) ? NaN : next() < 0.1 ? [0, -0, 1e-40, -3e9][Math.floor(next() * 4)]! : next() * 4 - 2);
  const values = Float32Array.from({ length: nRow * nCol }, cell);
  return { kind: 'dense', nRow, nCol, nnz: countPresent(values), values };
}

/** Pairs of an earlier output, then those of the one at work. */
function gradient(n: number, special: boolean): Float32Array {
  const next = numbers(n);
  const odd = (usual: number, ...others: number[]): number => (special && next() < (n === 8 ? 0.6 : 0.05) ? others[Math.floor(next() * others.length)]! : usual);
  return Float32Array.from({ length: 4 * n }, (_, i) => (i % 2 ? odd(next(), ...(n === 8 ? [Infinity] : [-1, 0, -0, 1e-42])) : odd(next() - 0.5, 0, -0, 1e20)));
}

/** The same work, straight from the definition. */
function plain({ nRow, nCol, values }: DenseMatrix, pairs: Float32Array): Pick<LinearColumns, 'load' | 'sum' | 'move' | 'project' | 'sums'> {
  const own = new Float32Array(2 * nRow);
  const sums = new Float64Array(2);
  const move = (value: (r: number) => number, step: number): void => {
    for (let r = 0; r < nRow; ++r) {
      const h = own[2 * r + 1]!;
      if (value(r) === value(r) && !(h < 0)) own[2 * r]! += f32(f32(h * value(r)) * step);
    }
  };
  return {
    sums,
    load(_, at, step) {
      own.set(pairs.subarray(at, at + 2 * nRow));
      if (step !== 0) move(() => 1, step);
    },
    sum(f, blocks) {
      const total = [0, 0];
      let part = [0, 0];
      let seen = 0;
      for (let r = 0; r < nRow; ++r) {
        const v = values[r * nCol + f]!;
        if (v !== v) continue;
        const h = own[2 * r + 1]!;
        if (!(h < 0)) part = [part[0]! + f32(own[2 * r]! * v), part[1]! + f32(f32(h * v) * v)];
        if (++seen % 2048 > 0 || !blocks) continue;
        total.forEach((_, i) => (total[i]! += part[i]!));
        part = [0, 0];
      }
      sums.set(total.map((t, i) => t + part[i]!));
    },
    move: (f, step) => move((r) => values[r * nCol + f]!, step),
    project(weights, out) {
      for (let r = 0; r < nRow; ++r) {
        weights.forEach((w, f) => {
          const v = values[r * nCol + f]!;
          if (v === v) out[r]! += f32(v * w);
        });
      }
    },
  };
}

/** Shows the first difference only. All of them take gigabytes to print. */
function same(got: readonly number[][], want: readonly number[][]): void {
  assert.deepEqual(got.map((v) => v.length), want.map((v) => v.length));
  got.forEach((numbers, i) => numbers.forEach((v, j) => assert.ok(Object.is(v, want[i]![j]), `${v} instead of ${want[i]![j]} at ${i}, ${j}`)));
}

/** Everything that rounds of training and predictions see. */
function work(columns: Pick<LinearColumns, 'load' | 'sum' | 'move' | 'project' | 'sums'>, { nRow, nCol }: FeatureMatrix, pairs: Float32Array, blocks: boolean): number[][] {
  const seen: number[][] = [];
  const steps = Float32Array.of(0.25, -1e-3, 0, 3, 1e-42, 1e38, Infinity);
  for (const [round, count] of [steps.length - 1, 5, 3, steps.length].entries()) {
    columns.load(pairs, round % 2 ? 2 * nRow : 0, [0, 0.125, -0.5, 0][round]!);
    for (let i = 0; i < 2 * nCol; ++i) {
      const f = (i * (round + 1)) % nCol;
      columns.sum(f, blocks);
      seen.push([...columns.sums]);
      const step = steps[i % count]!;
      if (step !== 0) columns.move(f, step);
    }
    const next = numbers(round);
    const out = Float32Array.from({ length: nRow }, (_, r) => (r % 5 ? next() : -0));
    columns.project(Float32Array.from({ length: nCol }, () => next() - 0.5), out);
    seen.push([...out]);
  }
  return seen;
}

describe('the columns for linear models', () => {
  const cases: [name: string, rows: number, cols: number, missing: number][] = [
    ['one row', 1, 3, 0],
    ['fewer rows than a step', 3, 5, 0.2],
    ['all values present', 4099, 6, 0],
    ['some values missing', 6001, 5, 0.3],
    ['few values present', 5000, 9, 0.95],
    ['nearly nothing', 8, 6, 0.9],
    ['an endless hessian', 8, 6, 0.3],
    ['blocks that end with the data', 4096, 4, 0],
  ];
  for (const [name, rows, cols, missing] of cases) {
    for (const special of [false, true]) {
      for (const blocks of [false, true]) {
        test(`${name}${special ? ', unusual gradient' : ''}${blocks ? ', in blocks' : ''}`, () => {
          const dense = table(rows, cols, missing);
          const pairs = gradient(rows, special);
          const want = work(plain(dense, pairs), dense, pairs, blocks);
          for (const m of [dense, toRows(dense)]) {
            same(work(linearColumns(m, blocks), m, pairs, blocks), want);
            same(without(() => work(linearColumns(m, blocks), m, pairs, blocks)), want);
          }
        });
      }
    }
  }

  test('come in the layout that suits them', () => {
    const layout = (missing: number, blocks: boolean): string => linearColumns(table(400, 5, missing), blocks).constructor.name;
    assert.equal(layout(0, false), 'GridColumns');
    assert.equal(layout(0, true), 'GridColumns');
    assert.equal(layout(0.3, false), 'GridColumns');
    assert.equal(layout(0.3, true), 'SparseColumns');
    assert.equal(layout(0.9, false), 'SparseColumns');
    assert.equal(without(() => layout(0, false)), 'SparseColumns');
    const { WebAssembly } = scope;
    scope.WebAssembly = { ...(WebAssembly as object), Module: Object, Memory: class { constructor() { throw new RangeError('no memory'); } } };
    try {
      assert.equal(layout(0, false), 'SparseColumns');
    } finally {
      scope.WebAssembly = WebAssembly;
    }
  });
});

test('dense linear margins and contributions match sparse rows, including partial blocks', () => {
  const next = numbers(42);
  const x = Array.from({ length: 32 }, () => Array.from({ length: 5 }, next));
  for (const outputs of [1, 3]) {
    const booster = new Booster({ booster: 'gblinear' });
    booster.update(new DMatrix(x, { label: x.map(() => Array.from({ length: outputs }, next)) }));
    for (const rows of [1, 4, 9, 10, 259]) {
      const shape = [rows, 5] as const;
      const baseMargin = { data: Float32Array.from({ length: rows * outputs }, next), shape: [rows, outputs] as const };
      for (const missing of [0, 0.2]) {
        const dense = table(rows, 5, missing);
        const { values, indices, indptr } = toRows(dense);
        const a = new DMatrix({ data: dense.values, shape }, { baseMargin });
        const b = new DMatrix({ format: 'csr', data: values, indices, indptr, shape }, { baseMargin });
        assert.deepEqual(booster.predict(a, { outputMargin: true }), booster.predict(b, { outputMargin: true }));
        assert.deepEqual(booster.predictContributions(a), booster.predictContributions(b));
      }
    }
  }
});

describe('weights are those of XGBoost 3.5.0', () => {
  const ROWS = 5000;
  const x = (gaps: boolean): Float32Array =>
    Float32Array.from({ length: ROWS * 4 }, (_, at) => {
      const i = Math.floor(at / 4);
      const f = at % 4;
      if (i === 1500 || i === 2600) return 1;
      return gaps && (i * (f + 3)) % 10 === 0 ? NaN : (((i * (7 + 4 * f)) % 23) - 11) / 8;
    });
  /** Every fifth hessian is 0. Large numbers that cancel each other show in which order everything is added up. */
  const pair = (kind: 'usual' | 'large' | 'endless'): { grad: Float32Array; hess: Float32Array } => {
    const grad = Float32Array.from({ length: ROWS }, (_, i) => (((i * 13) % 31) - 15) / 16);
    const hess = Float32Array.from({ length: ROWS }, (_, i) => (i % 5 ? (((i * 3) % 7) + 1) / 4 : 0));
    if (kind === 'large') grad.set([2 ** 60], 1500), grad.set([-(2 ** 60)], 2600);
    if (kind === 'endless') hess[13] = 3e38;
    return { grad, hess };
  };
  const shotgun: Params = { updater: 'shotgun' };
  const coordinate: Params = { updater: 'coord_descent' };
  const thrifty: Params = { ...coordinate, featureSelector: 'thrifty', topK: 2 };
  const cases: [name: string, gaps: boolean, kind: Parameters<typeof pair>[0], steps: Params[], weights: number[]][] = [
    ['shotgun', false, 'large', [shotgun, shotgun], [8.2429375e-5, -0.0014625497, -0.0006189844, -0.00167691, -7.8125e-5]],
    ['coord_descent', false, 'large', [coordinate, coordinate], [-0.0001249908, -0.0009844104, -0.00012975435, -0.001356098, -7.8125e-5]],
    ['thrifty', false, 'large', [thrifty, thrifty], [0, -0.0009391695, 0, -0.0013977295, -7.8125e-5]],
    ['greedy', false, 'large', [{ ...thrifty, featureSelector: 'greedy' }], [0, 0, 0, -0.0013344722, -3.90625e-5]],
    ['shotgun, gaps', true, 'large', [shotgun, shotgun], [-0.0003353154, -0.00043923498, -0.00077059167, -0.0020994167, -7.8125e-5]],
    ['coord_descent, gaps', true, 'large', [coordinate, coordinate], [0.0018528362, 0, -0.0010430565, 0, -7.8125e-5]],
    ['thrifty, gaps', true, 'large', [thrifty, thrifty], [0, 0, -0.00082386687, 0, -7.8125e-5]],
    ['another updater, gaps', true, 'large', [shotgun, coordinate], [0.00075876043, -0.00021961749, -0.0009068241, -0.0010497083, -7.8125e-5]],
    ['a very large hessian', false, 'endless', [shotgun, coordinate], [0, -4.999998e-39, 7.38564e-5, -1.0302058e-38, 1.666668e-39]],
    ['usual gradient, gaps', true, 'usual', [shotgun, coordinate], [0.0010200795, 0.0019570973, 0.00089004054, 0.0015719738, 0.000125]],
  ];
  for (const [name, gaps, kind, steps, weights] of cases) {
    test(name, () => {
      const run = (): number[] => {
        const data = new DMatrix({ data: x(gaps), shape: [ROWS, 4] }, { label: new Float32Array(ROWS) });
        const booster = new Booster({ booster: 'gblinear', baseScore: 0 });
        for (const params of steps) booster.setParams(params).boost(data, pair(kind));
        // Data that is new to the model goes another way.
        const fresh = booster.predict(new DMatrix({ data: x(gaps), shape: [ROWS, 4] }));
        same([Array.from(fresh)], [Array.from(booster.predict(data))]);
        const { model } = JSON.parse(booster.save('json')).learner.gradient_booster;
        return model.weights.map(f32);
      };
      same([run()], [weights.map(f32)]);
      same([without(run)], [weights.map(f32)]);
    });
  }

  test('also when a round is repeated for lack of memory', () => {
    const run = (failing: boolean): number[] => {
      const data = new DMatrix({ data: x(false), shape: [ROWS, 4] }, { label: x(true).filter((_, i) => i % 4 === 0).map((v) => v || 0) });
      const booster = new Booster({ booster: 'gblinear', updater: 'coord_descent', featureSelector: 'shuffle', tolerance: 1e-4 });
      const { from } = Uint32Array;
      if (failing) {
        Uint32Array.from = () => { throw new RangeError('Array buffer allocation failed'); };
        try {
          assert.throws(() => booster.update(data, 0), RangeError);
        } finally {
          Uint32Array.from = from;
        }
      }
      for (let i = 0; i < 4; ++i) booster.update(data, i);
      return Array.from(booster.predict(data));
    };
    same([run(true)], [run(false)]);
  });
});
