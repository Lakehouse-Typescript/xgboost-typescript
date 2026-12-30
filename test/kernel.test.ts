/** The WebAssembly kernel and the plain loops have to agree in every bit. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';
import { describe, test } from 'node:test';
import { Booster, DMatrix, train, type Params } from '../src/index.ts';
import * as double from '../src/math/double.ts';
import { argsortStable, introsort, sortFloats } from '../src/math/sort.ts';
import { divideRows, HistKernel, type HistExports } from '../src/tree/kernel.ts';
import { numbers } from './support/data.ts';

const scope = globalThis as { WebAssembly?: unknown };

function without<T>(run: () => T): T {
  const saved = scope.WebAssembly;
  scope.WebAssembly = undefined;
  try {
    return run();
  } finally {
    scope.WebAssembly = saved;
  }
}

function model(params: Params, cols: number, missing: number, outputs = 1): Uint8Array {
  const next = numbers(cols);
  const rows = 9000;
  const data = Float32Array.from({ length: rows * cols }, () => (next() < missing ? NaN : next()));
  const label = Array.from({ length: rows }, (_, i) =>
    Array.from({ length: outputs }, (_, k) => (data[i * cols + k]! || 0) * (data[i * cols + 1]! || 0) + next() / 9),
  );
  return train(params, new DMatrix({ data, shape: [rows, cols] }, { label }), { numBoostRound: 4 }).booster.save();
}

describe('the histogram kernel equals the plain loops', () => {
  const cases: [string, Params, number, number, number?][] = [
    ['with bins of one byte', {}, 7, 0],
    ['with bins of two bytes', { maxBin: 700 }, 8, 0],
    ['with missing values', {}, 5, 0.3],
    ['with sampled columns and rows', { colsampleBytree: 0.6, colsampleBynode: 0.8, subsample: 0.7, seed: 4 }, 11, 0.1],
    ['with several outputs', { multiStrategy: 'multi_output_tree' }, 6, 0, 3],
    ['with new bins in every round', { treeMethod: 'approx', maxDepth: 4 }, 6, 0.1],
    ['with many leaves', { growPolicy: 'lossguide', maxLeaves: 60, maxDepth: 0 }, 9, 0],
  ];
  for (const [name, params, cols, missing, outputs] of cases) {
    test(name, () => {
      assert.deepEqual(model(params, cols, missing, outputs), without(() => model(params, cols, missing, outputs)));
    });
  }

  test('for trees with one and with several outputs in turn', () => {
    const next = numbers(3);
    const x = Float32Array.from({ length: 6 * 4000 }, () => next());
    const y = Float32Array.from({ length: 3 * 4000 }, (_, i) => x[6 * Math.floor(i / 3)]! * (1 + (i % 3)) + next() / 9);
    const run = (): Uint8Array[] => {
      const data = new DMatrix({ data: x, shape: [4000, 6] }, { label: { data: y, shape: [4000, 3] } });
      return (['one_output_per_tree', 'multi_output_tree', 'one_output_per_tree'] as const).map((multiStrategy) =>
        train({ multiStrategy, maxDepth: 4 }, data, { numBoostRound: 2 }).booster.save());
    };
    assert.deepEqual(run(), without(run));
  });

  test('for nodes with all rows but one', () => {
    const rows = 3000;
    const next = numbers(8);
    // The first split takes one row in the middle out, and no node can subtract its sibling.
    const x = Float32Array.from({ length: 3 * rows }, (_, i) => (i % 3 === 0 ? Number(i === 3 * 1000) : next()));
    const label = Float32Array.from({ length: rows }, (_, i) => (i === 1000 ? 1e4 : x[3 * i + 1]! + x[3 * i + 2]!));
    const run = (): string => {
      const data = new DMatrix({ data: x, shape: [rows, 3] }, { label });
      return train({ maxDepth: 3, minChildWeight: 0, maxCachedHistNode: 1 }, data, { numBoostRound: 2 }).booster.dump({ withStats: true }).join();
    };
    const trees = run();
    assert.match(trees, /cover=2999/);
    assert.equal(trees, without(run));
  });

  test('when there is no room for the gradient', () => {
    const wasm = (globalThis as unknown as { WebAssembly: { Memory: new (size: object) => object } }).WebAssembly;
    const { Memory } = wasm;
    const plain = without(() => model({}, 7, 0));
    for (const failing of [1, 2]) {
      let left = failing;
      let made = 0;
      wasm.Memory = new Proxy(Memory, {
        construct: (t, [size]: [object]) => {
          if (left-- > 0) throw new RangeError('no');
          ++made;
          return new t(size);
        },
      });
      try {
        assert.deepEqual(model({}, 7, 0), plain);
      } finally {
        wasm.Memory = Memory;
      }
      assert.equal(made, 2 - failing);
    }
  });

  test('in the memory of earlier bins', () => {
    const memory = (k: HistKernel | null): object => k!.grid.buffer;
    const first = HistKernel.create(1 << 14, 2, 200, 400);
    assert.equal(memory(HistKernel.create(1 << 14, 2, 190, 380, first)), memory(first));
    // Every row takes 4 bytes for itself, 8 for its gradient and one for each of its two bins.
    const spare = first!.grid.buffer.byteLength - (first!.grid.byteOffset - 4 * 2 ** 14);
    const rows = Math.floor(spare / 14);
    assert.equal(memory(HistKernel.create(rows - 1, 2, 200, 400, first)), memory(first));
    assert.notEqual(memory(HistKernel.create(rows + 2, 2, 200, 400, first)), memory(first));
    // The hessian changes, so every round has other bins.
    const params = { treeMethod: 'approx', objective: 'binary:logistic', maxDepth: 3 } as const;
    const next = numbers(9);
    const x = Float32Array.from({ length: 5 * 6000 }, () => (next() < 0.1 ? NaN : next()));
    const label = Array.from({ length: 6000 }, (_, i) => Number((x[5 * i]! || 0) + next() > 0.9));
    const run = (): Uint8Array => train(params, new DMatrix({ data: x, shape: [6000, 5] }, { label }), { numBoostRound: 6 }).booster.save();
    const wasm = (globalThis as unknown as { WebAssembly: { Memory: new (size: object) => object } }).WebAssembly;
    const { Memory } = wasm;
    let made = 0;
    wasm.Memory = new Proxy(Memory, { construct: (t, [size]: [object]) => (++made, new t(size)) });
    try {
      assert.deepEqual(run(), without(run));
    } finally {
      wasm.Memory = Memory;
    }
    assert.ok(made < 3, `${made}`);
  });

  test('for nodes without rows', () => {
    const kernel = HistKernel.create(1 << 14, 1, 4, 4)!;
    const [first, others] = [Uint8Array.of(1, 0, 0, 0, 0), Uint8Array.of(0, 1, 1, 1, 1)];
    const scratch = new Uint32Array(4);
    kernel.grid.fill(0);
    kernel.rows.set([3, 1, 2, 0]);
    for (const goLeft of [first, others]) assert.equal(kernel.split(0, goLeft, 1, 1, scratch), 1);
    assert.equal(kernel.split(0, first, 1, 3, scratch), 3);
    assert.equal(kernel.split(0, others, 1, 3, scratch), 1);
    assert.deepEqual([...kernel.rows.subarray(0, 4)], [3, 1, 2, 0]);
    const divide = { divide1: () => assert.fail(), divide2: () => assert.fail() } as unknown as HistExports;
    for (const wide of [false, true]) assert.equal(divideRows(divide, wide, 8, 8, 0, 0, 0, 0), 0);
  });

  test('at addresses with the highest bit', () => {
    const left = 2 ** 31 - 8;
    const calls = { divide1: () => (left + 4 * 5) | 0 } as unknown as HistExports;
    assert.equal(divideRows(calls, false, 0, 40, 0, 0, left, 0), 5);
  });

  test('and is in use', () => {
    assert.notEqual(HistKernel.create(1 << 17, 8, 256, 1000), null);
    assert.equal(HistKernel.create(25, 4, 256, 1000), null);
    assert.equal(without(() => HistKernel.create(1 << 17, 8, 256, 1000)), null);
  });
});

describe('predictions and SHAP values of the kernels equal the plain loops', () => {
  const cases: [string, Params, number, number, number?][] = [
    ['with missing values', { maxDepth: 5 }, 6, 0.2],
    ['with trees below the levels in memory', { maxDepth: 12, minChildWeight: 0 }, 4, 0.1],
    ['with one split', { maxDepth: 1 }, 3, 0],
    ['with vector leaves', { multiStrategy: 'multi_output_tree', maxDepth: 4 }, 5, 0.1, 3],
    ['with weighted trees', { booster: 'dart', rateDrop: 0.5, seed: 3 }, 5, 0.1],
    ['with more columns than splits', { maxDepth: 2 }, 80, 0],
  ];
  for (const [name, params, cols, missing, outputs] of cases) {
    test(name, () => {
      const booster = Booster.load(model(params, cols, missing, outputs));
      const next = numbers(cols + 1);
      const rows = 700;
      const x = { data: Float32Array.from({ length: rows * cols }, () => (next() < missing ? NaN : next())), shape: [rows, cols] as const };
      const few = { data: x.data.subarray(0, 40 * cols), shape: [40, cols] as const };
      const run = (): Float32Array[] => [
        booster.predict(x),
        booster.predictLeaf(x),
        booster.predictContributions(x),
        booster.predictInteractions(few),
      ];
      const values = run();
      assert.deepEqual(values, without(run));
      // Contributions add up to the margin.
      const margin = booster.predict(x, { outputMargin: true });
      const width = values[2]!.length / margin.length;
      margin.forEach((want, i) => {
        const sum = values[2]!.subarray(i * width, (i + 1) * width).reduce((s, v) => s + v, 0);
        assert.ok(Math.abs(sum - want) < 1e-3 * Math.max(1, Math.abs(want)), `row ${i}: ${sum} and ${want}`);
      });
    });
  }
});

test('numeric trees trained without missing values route new NaNs like single rows', () => {
  const booster = Booster.load(model({ maxDepth: 6 }, 4, 0), { nthread: 1 });
  const next = numbers(17);
  // Enough rows for the kernel and a final block of one.
  const rows = Array.from({ length: 4097 }, (_, i) => Array.from({ length: 4 }, (_, j) => (i & (1 << j) ? NaN : next())));
  const margins = () => booster.predict(rows, { outputMargin: true });
  const leaves = () => booster.predictLeaf(rows);
  const all = margins();
  assert.deepEqual(all, without(margins));
  assert.deepEqual(leaves(), without(leaves));
  for (const i of [0, 1, 2, 4, 8, 15, 255, 256, 4096]) assert.equal(all[i], booster.predict([rows[i]!], { outputMargin: true })[0]);
});

test('weighted class margins and leaf ids agree for either sign of NaN and a partial block', () => {
  const next = numbers(73);
  const trainRows = Array.from({ length: 600 }, () => [next() < 0.2 ? NaN : next(), next()]);
  const label = trainRows.map(([a, b]) => (a! >= 0.3 ? 1 + Number(b! >= 0.5) : 0));
  const data = new DMatrix(trainRows, { label });
  const params = { booster: 'dart', rateDrop: 0.4, seed: 15, nthread: 1, objective: 'multi:softprob', numClass: 3, maxDepth: 3 } as const;
  const { booster } = train(params, data, { numBoostRound: 12 });
  const splits = booster.treeTable().filter((node) => node.feature !== null);
  assert.ok(splits.some((node) => node.missing === node.yes));
  assert.ok(splits.some((node) => node.missing === node.no));

  const rows = 4097;
  const values = Float32Array.from({ length: 2 * rows }, next);
  const bits = new Uint32Array(values.buffer);
  for (let i = 0; i < rows; i += 2) {
    bits[2 * i] = i % 4 === 0 ? 0xffc00001 : 0x7f800001;
  }
  const input = { data: values, shape: [rows, 2] as const };
  const options = { outputMargin: true, iterationRange: [1, 11] as const };
  const predict = () => [booster.predict(input, options), booster.predictLeaf(input)] as const;
  const all = predict();
  assert.deepEqual(all, without(predict));
  for (const r of [0, 1, 2, 255, 256, rows - 1]) {
    const row = [values.subarray(2 * r, 2 * r + 2)];
    assert.deepEqual(all[0].row(r), booster.predict(row, options).row(0));
    assert.deepEqual(all[1].row(r), booster.predictLeaf(row).row(0));
  }
});

test('categories pass the kernel like single rows', () => {
  const next = numbers(8);
  const table = (rows: number, codes: number): (number | null)[][] =>
    Array.from({ length: rows }, () => [Math.floor(next() * codes), next(), next() < 0.1 ? null : Math.floor(next() * 5)]);
  const x = table(3000, 70);
  const label = x.map(([a, b, c]) => ((a! * 7) % 5) + b! * ((c ?? 2) % 3));
  const featureTypes = ['c', 'float', 'c'] as const;
  for (const params of [{ maxDepth: 5 }, { maxDepth: 11, minChildWeight: 0 }, { maxDepth: 4, maxCatToOnehot: 100 }]) {
    const booster = train(params, new DMatrix(x, { label, featureTypes }), { numBoostRound: 6 }).booster;
    // Some codes are new to the model. The kernel starts at 65,536 steps.
    const rows = table(4000, 200);
    // Untyped data may also hold numbers that are no codes.
    rows.push([-0.5, 0.5, 1], [-3, 0.5, 1e20], [31.5, 0.1, 2.5], [2 ** 24, 0.9, -0], [2 ** 31, 0.2, 4]);
    const all = (): Float32Array => booster.predictLeaf(new DMatrix(rows));
    const single = rows.flatMap((row) => [...booster.predictLeaf(new DMatrix([row]))]);
    assert.deepEqual([...all()], single);
    assert.deepEqual([...without(all)], single);
  }
});

// Digests of what the functions of `Math` in Node.js 22 return.
const RECORDED = {
  exp: '0315279a47ff589e',
  expm1: '9bdf27c8f61004bf',
  log: '336c30a18032bc9c',
  log1p: '5d6e2a2ffeb804a8',
  log2: 'a4dd45eb511f0d1f',
  pow: 'bb1e39e79602a1ad',
  tanh: '2bc32c1862d421c8',
};

test('exponentials and logarithms are those of V8 in every bit', () => {
  const next = numbers(5);
  const bits = new Uint32Array(2);
  const value = new Float64Array(bits.buffer);
  // Around the borders of the intervals they work with, then numbers of any size.
  const borders = [
    0, 5e-324, 2 ** -1022, 2 ** -54, 2 ** -29, 2 ** -28, 0.29289322, 0.34657359, 0.41421356, 0.5, Math.SQRT1_2, 1, 1.03972077, Math.SQRT2, 2,
    22, 38.8162421, 2 ** 53, 708.39641853, 709.78271289, 745.1332191, Number.MAX_VALUE, Infinity, NaN,
  ];
  const values = borders.flatMap((v) => Array.from({ length: 80 }, (_, i) => v * (1 + (i - 40) * 2 ** -52) + (i % 2) * v * 1e-7 * (next() - 0.5)));
  for (let i = 0; i < 40000; ++i) {
    bits[0] = next() * 2 ** 32;
    bits[1] = (((i % 2 ? 1003 + next() * 40 : next() * 2047) | 0) << 20) | (next() * 2 ** 20);
    values.push(value[0]!, next() * 750, next() * 3, i);
  }
  const all = [...values, ...values.map((v) => -v)];
  const exponents = all.map(next);
  const digest = (run: (x: number, y: number) => number): string => {
    const out = Float64Array.from(all, (v, i) => run(v, exponents[i]!)).map((v) => (v === v ? v : NaN));
    return createHash('sha256').update(out).digest('hex').slice(0, 16);
  };
  const { exp, expm1, log, log1p, tanh } = double;
  // These two work with a part of all numbers.
  const log2 = (x: number): number => double.log2(1 + Math.abs(x));
  const pow = (x: number, y: number): number => double.pow(Math.abs(x), y);
  const found = Object.entries({ exp, expm1, log, log1p, log2, pow, tanh }).map(([name, run]) => [name, digest(run)]);
  assert.deepEqual(Object.fromEntries(found), RECORDED);
});

test('no result depends on the last bits of `Math` in one engine', () => {
  const source = new URL('../src/', import.meta.url);
  const found = readdirSync(source, { recursive: true, encoding: 'utf8' })
    .filter((name) => name.endsWith('.ts'))
    .flatMap((name) => {
      const code = readFileSync(new URL(name, source), 'utf8').replace(/\/\*[^]*?\*\/|\/\/.*/g, '');
      return [...code.matchAll(/\bMath\.(?:a?(?:sin|cos|tan)h?|atan2|exp|expm1|log|log1p|log2|log10|pow|cbrt|hypot)\b|= Math;|(?<!\b(?:2|10) )\*\* (?!\d)[^;]*/g)].map((m) => `${name.replaceAll('\\', '/')} ${m[0]}`);
    });
  // A first guess that is corrected, the start of an iteration, and the size of a buffer. Whole powers are exact everywhere.
  assert.deepEqual(found.sort(), ['booster/quadrature.ts Math.cos', 'math/format.ts Math.log10', 'threads/memory.ts Math.log2']);
});

test('trees of any depth work', () => {
  const n = 5000;
  const ids = Uint32Array.from({ length: n + 1 }, (_, i) => i);
  const x = { format: 'csr', indptr: ids, indices: ids.subarray(0, n), data: new Float32Array(n).fill(1), shape: [n, n] } as const;
  const data = new DMatrix(x, { label: ids.subarray(0, n) });
  const { booster } = train({ maxDepth: 0, minChildWeight: 0, maxBin: 4, lambda: 0 }, data, { numBoostRound: 1 });
  assert.ok(booster.dump({ format: 'json' })[0]!.includes('"depth": 2000'));
  assert.deepEqual(Booster.load(booster.save('json')).save(), booster.save());
  const row = { ...x, indptr: [0, 1], indices: [n - 1], data: [1], shape: [1, n] } as const;
  const sum = booster.predictContributions(row).reduce((s, v) => s + v, 0);
  assert.ok(Math.abs(sum - booster.predict(row)[0]!) < 1);
});

test('the order of floats equals that of the built-in sort', () => {
  const next = numbers(4);
  const special = [0, -0, 1, -1, Infinity, -Infinity, 1e-42, -1e-42];
  const kinds = [next, () => (next() - 0.5) * 1e30, () => Math.floor(next() * 9) - 4, () => special[Math.floor(next() * 8)]!];
  for (const n of [0, 1, 1199, 1200, 5000]) {
    for (const kind of kinds) {
      const key = new Float32Array(n + 1).map(kind).subarray(1);
      const rows = Array.from(key, (_, i) => i);
      const by = (sign: number) => (a: number, b: number): number => (key[a] === key[b] ? 0 : sign * (key[a]! < key[b]! ? -1 : 1));
      assert.deepEqual([...argsortStable(key)], rows.toSorted(by(1)));
      assert.deepEqual([...argsortStable(key, true)], rows.toSorted(by(-1)));
    }
  }
  // Nothing is sorted around NaN, but every row stays.
  const key = Float32Array.from({ length: 2000 }, (_, i) => (i % 50 === 0 ? NaN : next()));
  assert.equal(new Set(argsortStable(key)).size, 2000);
});

test('NaN and the two zeros end up where the C++ library leaves them', () => {
  // Numbers, their order by `std::sort`, and the rows by `std::stable_sort`, ascending and descending.
  const recorded: [number[], number[], number[], number[]][] = [
    [
      [3, -0, -2, 3, 0, -0, 3, -2, -0],
      [-2, -2, -0, 0, -0, -0, 3, 3, 3],
      [2, 7, 1, 4, 5, 8, 0, 3, 6],
      [0, 3, 6, 1, 4, 5, 8, 2, 7],
    ],
    [
      [NaN, 0, 0, -1, NaN, 0, -1, 0, 0, -2, NaN, 2, 1, -1, 0, -3, 0, -0, -0, -0, 0, 1, -0, 0],
      [-3, -2, -1, -1, -1, 0, 0, -0, 0, -0, -0, -0, 0, 0, 1, 2, NaN, 0, 0, 0, NaN, 0, 1, NaN],
      [0, 15, 9, 3, 13, 1, 2, 4, 6, 5, 7, 8, 10, 14, 16, 17, 18, 19, 20, 22, 23, 12, 21, 11],
      [0, 11, 12, 21, 1, 2, 7, 8, 14, 16, 17, 18, 19, 20, 22, 23, 3, 4, 5, 6, 13, 9, 10, 15],
    ],
    [
      [
        -1, NaN, 2, 1, -0, NaN, -2, -0, NaN, NaN, 0, 0, 0, -0, -0, -2, -0, 1, 0, -1, -0, -0, 2, -1, -3, -3, 0,
        -2, 0, -0, -2, -3, -2, 0, -3, -3, 2, NaN, 0, -3, 2,
      ],
      [
        -3, -3, -3, -3, -3, -3, -2, -2, -2, -2, -2, -1, -1, -1, -0, -0, 0, -0, 0, -0, 0, 0, -0, 0, 0, -0, -0, 0,
        0, -0, 1, 1, 2, NaN, 2, 2, NaN, NaN, NaN, 2, NaN,
      ],
      [
        6, 15, 0, 1, 19, 4, 7, 14, 16, 18, 20, 3, 17, 2, 5, 8, 9, 24, 25, 31, 34, 35, 27, 30, 32, 23, 21, 26,
        28, 29, 33, 22, 36, 37, 39, 10, 11, 12, 13, 38, 40,
      ],
      [
        2, 17, 7, 14, 16, 18, 20, 0, 1, 3, 4, 5, 19, 6, 8, 9, 22, 36, 21, 26, 28, 29, 33, 23, 27, 30, 32, 24,
        25, 31, 34, 35, 37, 40, 10, 11, 12, 13, 38, 15, 39,
      ],
    ],
  ];
  for (const [numbers, sorted, up, down] of recorded) {
    const key = Float32Array.from(numbers);
    assert.deepEqual([...argsortStable(key)], up);
    assert.deepEqual([...argsortStable(key, true)], down);
    introsort(key);
    assert.deepEqual([...key], sorted);
  }
});

test('sorting floats equals the built-in sort', () => {
  const next = numbers(3);
  for (const n of [0, 1, 1199, 1200, 5000]) {
    for (const scale of [1, 1e-38, 1e30]) {
      const a = Float32Array.from({ length: n }, () => (next() - 0.5) * scale || 0);
      if (n > 10) a.set([Infinity, -Infinity, 0, 3, 3]);
      const want = a.slice().sort();
      assert.deepEqual(sortFloats(a, new Float32Array(n), n).subarray(0, n), want);
    }
  }
});
