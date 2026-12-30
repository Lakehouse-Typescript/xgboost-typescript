import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { Booster, DMatrix, setWarningHandler, train, type ArrowTableInput, type MatrixInput, type MetaInfo, type SparseInput } from '../src/index.ts';
import { datasetOf } from '../src/api/dmatrix.ts';
import { failure, problem } from './support/data.ts';

const rows = [
  [1, 0, 3],
  [4, null, 6],
  [undefined, 8, 9],
  [7, 5, 2],
];

/** The same table in every accepted form. */
const forms: Record<string, MatrixInput> = {
  rows,
  'typed rows': rows.map((r) => Float64Array.from(r, (v) => v ?? NaN)),
  dense: { data: rows.flat().map((v) => v ?? NaN), shape: [4, 3] },
  csr: { format: 'csr', indptr: [0, 3, 5, 7, 10], indices: [0, 1, 2, 2, 0, 1, 2, 0, 1, 2], data: [1, 0, 3, 6, 4, 8, 9, 7, 5, 2], shape: [4, 3] },
  csc: { format: 'csc', indptr: [0, 3, 6, 10], indices: [0, 1, 3, 0, 2, 3, 0, 1, 2, 3], data: [1, 4, 7, 0, 8, 5, 3, 6, 9, 2], shape: [4, 3] },
};

describe('input formats', () => {
  test('dense counts distinguish both signs of NaN and infinity in blocks and tails', () => {
    // Two NaN payloads, signed zeros, subnormal and largest finite values.
    const bits = Uint32Array.of(0x7fc00001, 0xff800001, 0, 0x80000000, 1, 0xff7fffff, 0x7f7fffff);
    const values = new Float32Array(bits.buffer);
    const input = { data: values, shape: [1, values.length] as const };
    assert.equal(new DMatrix(input).numPresent, 5);
    for (const sign of [Infinity, -Infinity]) {
      for (let i = 0; i < values.length; ++i) {
        const saved = bits[i]!;
        values[i] = sign;
        assert.throws(() => new DMatrix(input), /contains `Infinity`/);
        bits[i] = saved;
      }
    }
    const padded = Float32Array.of(Infinity, ...values, -Infinity);
    const booster = train({}, new DMatrix(input, { label: [1] }), { numBoostRound: 1 }).booster;
    assert.deepEqual(booster.predict({ ...input, data: padded.subarray(1, -1) }), booster.predict(input));
  });

  test('all of them give the same model', () => {
    const models = Object.values(forms).map((x) =>
      train({ minChildWeight: 0, maxDepth: 3 }, new DMatrix(x, { label: [1, 2, 3, 4] }), { numBoostRound: 5 }).booster.save('json'),
    );
    assert.equal(new Set(models).size, 1);
  });

  test('shuffled sparse rows keep column and value pairs, including signed zeros', () => {
    const sizes = [0, 2, 8, 32, 33, 129, 0, 1500];
    const indptr = [0];
    const sorted: number[] = [];
    const indices: number[] = [];
    for (const n of sizes) {
      const row = Array.from({ length: n }, (_, i) => i * 2);
      sorted.push(...row);
      indices.push(...row.reverse());
      indptr.push(indices.length);
    }
    const value = (i: number) => -i / 2;
    const input = { format: 'csr', shape: [sizes.length, 3000], indptr, indices, data: Float32Array.from(indices, value) } as const;
    const matrix = datasetOf(new DMatrix(input)).table;
    assert.equal(matrix.kind, 'csr');
    assert.deepEqual([...matrix.indptr], indptr);
    assert.deepEqual([...matrix.indices], sorted);
    assert.deepEqual([...matrix.values], sorted.map(value));
    assert.deepEqual([...input.data], indices.map(value));
    for (const n of [3, 33]) {
      const repeated = Array.from({ length: n }, (_, i) => i === n - 1 ? 0 : i);
      const duplicate = { ...input, shape: [1, n], indptr: [0, n], indices: repeated, data: repeated } as const;
      assert.throws(() => new DMatrix(duplicate), failure('ERR_INVALID_DATA', /Row 0 lists column 0 twice/));
    }
  });

  test('sparse prediction leaves borrowed arrays untouched and skips missing entries before sorting', () => {
    const input = { format: 'csr', shape: [2, 3], indptr: [0, 3, 5], indices: Uint32Array.of(2, 1, 0, 2, 0), data: Float32Array.of(3, 0, 1, 6, 4) } as const;
    const original = structuredClone(input);
    const booster = train({ minChildWeight: 0 }, new DMatrix(rows, { label: [1, 2, 3, 4] }), { numBoostRound: 3 }).booster;
    assert.deepEqual(booster.predict(input), booster.predict(rows.slice(0, 2)));
    assert.deepEqual(input, original);
    const sparse = { ...input, indices: [2, 0, 0, 2, 0], data: [3, -99, 1, NaN, 4] };
    const m = datasetOf(new DMatrix(sparse, { missing: -99 })).table;
    assert.equal(m.kind, 'csr');
    assert.deepEqual([...m.indptr], [0, 2, 3]);
    assert.deepEqual([...m.indices], [0, 2, 0]);
    assert.deepEqual([...m.values], [1, 3, 4]);
  });

  test('sparse offsets must be integers in both layouts', () => {
    for (const format of ['csr', 'csc'] as const) {
      for (const offset of [NaN, 0.5, 2]) {
        const bad = { format, shape: [2, 2], indptr: [0, offset, 1], indices: [0], data: [2] } as const;
        assert.throws(() => new DMatrix(bad), failure('ERR_INVALID_DATA', /indptr/));
      }
    }
  });

  test('type maps follow the names given to positional rows, dense arrays and sparse matrices', () => {
    const featureNames = ['rides', 'dock', 'fare'];
    const featureTypes = { fare: 'q', dock: 'c' } as const;
    const label = [1, 2, 3, 4];
    const positional = new DMatrix(rows, { label, featureNames, featureTypes: ['float', 'c', 'q'] });
    const fit = (d: DMatrix) => train({ minChildWeight: 0 }, d, { numBoostRound: 3 }).booster;
    const reference = fit(positional);
    for (const input of Object.values(forms)) {
      const data = new DMatrix(input, { label, featureNames, featureTypes });
      assert.deepEqual(data.featureNames, featureNames);
      assert.deepEqual(data.featureTypes, positional.featureTypes);
      const restored = Booster.load(fit(data).save());
      assert.deepEqual(restored.featureTypes, positional.featureTypes);
      assert.deepEqual(restored.predict([{ fare: 6, rides: 4, dock: null }]), reference.predict([[4, null, 6]]));
    }
    assert.throws(() => new DMatrix(rows, { featureTypes }), /need named columns/);
    assert.throws(() => new DMatrix(rows, { featureNames, featureTypes: { cost: 'q' } }), /unknown column "cost"/);
    assert.throws(() => new DMatrix([[-1]], { featureNames: ['a'], featureTypes: { a: 'c' } }), /Categories are integers/);
  });

  test('named columns, records and Arrow tables agree', () => {
    const columns = { size: [1, 2.5, null, 4], city: ['Hue', 'Hanoi', null, 'Hue'], open: [true, false, true, undefined] };
    const names = ['size', 'city', 'open'] as const;
    const records = [0, 1, 2, 3].map((i) => Object.fromEntries(names.map((n) => [n, columns[n][i]])));
    const arrow: ArrowTableInput = {
      numRows: 4,
      schema: { fields: names.map((name) => ({ name })) },
      getChildAt: (i) => ({ get: (r) => columns[names[i]!][r] }),
    };
    const matrices = [{ columns }, records, arrow].map((x) => new DMatrix(x, { label: [1, 2, 3, 4] }));
    for (const d of matrices) {
      assert.deepEqual([d.numRows, d.numCols, d.numPresent], [4, 3, 9]);
      assert.deepEqual(d.featureNames, ['size', 'city', 'open']);
      assert.deepEqual(d.featureTypes, ['float', 'c', 'i']);
      assert.deepEqual(d.categories, [null, ['Hanoi', 'Hue'], null]);
    }
    const models = matrices.map((d) => train({ minChildWeight: 0 }, d, { numBoostRound: 3 }).booster.save('json'));
    assert.equal(new Set(models).size, 1);
  });

  test('Arrow projections reject ambiguous fields before reading any vectors', () => {
    const table = {
      numRows: 3,
      schema: { fields: [{ name: 'id' }, { name: 'id' }] },
      getChildAt: () => assert.fail('read ambiguous column'),
    };
    assert.throws(() => new DMatrix(table, { featureNames: ['id'] }), failure('ERR_INVALID_DATA', /must be unique/));
    assert.throws(() => new DMatrix({ ...table, schema: { fields: Array(1) } }), failure('ERR_INVALID_DATA', /Field 0/));
    const short = { ...table, schema: { fields: [{ name: 'x' }] }, getChildAt: () => ({ length: 1, get: () => 5 }) };
    assert.throws(() => new DMatrix(short), failure('ERR_INVALID_DATA', /has 1 values, expected 3/));
  });

  test('Arrow decimal coefficients retain their scale in plain and encoded vectors', () => {
    const decimal = { kind: 'Decimal128', scale: 2 };
    function column(type: unknown, values: (number | bigint | null)[]) {
      const matrix = new DMatrix({
        numRows: values.length,
        schema: { fields: [{ name: 'price', type }] },
        getChildAt: () => ({ length: values.length, get: (i) => values[i] }),
      });
      return datasetOf(matrix).table.values;
    }
    for (const type of [decimal, { kind: 'Dictionary', value: decimal }, { kind: 'RunEndEncoded', values: { type: decimal } }]) {
      assert.deepEqual(column(type, [1234, -5678n, null]), Float32Array.of(12.34, -56.78, NaN));
    }
    assert.deepEqual(column({ kind: 'decimal', scale: -2 }, [5n]), Float32Array.of(500));
    assert.throws(() => column({ ...decimal, scale: 1.5 }, [1]), failure('ERR_INVALID_DATA', /integer Arrow decimal scale/));
    assert.throws(() => column(decimal, [1.5]), failure('ERR_INVALID_DATA', /decimal coefficient/));
    const cycle: { kind: string; value?: unknown } = { kind: 'Dictionary' };
    cycle.value = cycle;
    assert.throws(() => column(cycle, [1]), failure('ERR_INVALID_DATA', /Cyclic/));
  });

  test('`missing` marks entries', () => {
    const d = new DMatrix([[1, -999], [-999, 2]], { missing: -999 });
    assert.equal(d.numPresent, 2);
    assert.equal(new DMatrix({ data: [1, Infinity], shape: [1, 2] }, { missing: Infinity }).numPresent, 1);
    assert.equal(new DMatrix({ columns: { a: [0, 1], b: [2, 0] } }, { missing: 0 }).numPresent, 2);
    // Compared in single precision, the precision of the stored values.
    assert.equal(new DMatrix({ data: Float32Array.of(0.1, 1), shape: [2, 1] }, { missing: 0.1 }).numPresent, 1);
  });

  test('`null` and `undefined` are missing in every format', () => {
    const cases: MatrixInput[] = [
      [[1, null], [undefined, 2]],
      { data: [1, null, undefined, 2], shape: [2, 2] },
      { format: 'csr', indptr: [0, 2, 4], indices: [0, 1, 0, 1], data: [1, null, undefined, 2], shape: [2, 2] },
      { columns: { a: [1, null], b: [undefined, 2] } },
      [{ a: 1, b: null }, { b: 2 }],
    ];
    for (const c of cases) assert.equal(new DMatrix(c).numPresent, 2);
  });

  test('records typed as an interface and names of object members work', () => {
    interface Row {
      age: number;
      city: string | null;
    }
    const people: Row[] = [{ age: 1, city: 'Hue' }, { age: 2, city: null }];
    assert.deepEqual(new DMatrix(people).featureTypes, ['float', 'c']);
    const d = new DMatrix({ columns: { constructor: [1, 2], toString: [3, 4] } });
    assert.deepEqual(d.featureNames, ['constructor', 'toString']);
    assert.deepEqual(new DMatrix([{ a: 1 }, { a: 2, valueOf: 3 } as Record<string, number>]).numCols, 2);
  });

  test('records may have a column named "length"', () => {
    const d = new DMatrix([{ length: 3, width: 1 }, { length: 0, width: 2 }]);
    assert.deepEqual([d.featureNames, d.numRows], [['length', 'width'], 2]);
    assert.throws(() => new DMatrix([{ length: 3 }, 5 as never]), failure('ERR_INVALID_DATA', /Row 1 is the number 5/));
  });

  test('tables with many columns are read quickly', () => {
    const names = Array.from({ length: 20_000 }, (_, i) => `c${i}`);
    const start = performance.now();
    const d = new DMatrix({ columns: Object.fromEntries(names.map((n, i) => [n, [i, 1]])) });
    const { booster } = train({ maxDepth: 1 }, d.set({ label: [0, 1] }), { numBoostRound: 1 });
    assert.equal(booster.predict([Object.fromEntries(names.map((n) => [n, 1]))]).length, 1);
    assert.ok(performance.now() - start < 5000);
  });

  test('integer categories keep their values', () => {
    const d = new DMatrix({ columns: { zip: [900, 100, 500, 100] } }, { featureTypes: { zip: 'c' } });
    assert.deepEqual(d.categories, [[100, 500, 900]]);
    assert.deepEqual(new DMatrix({ columns: { id: Int32Array.of(1, 2) } }).featureTypes, ['int']);
  });

  test('names pick columns of named data', () => {
    const people = [{ id: 1, age: 31, city: 'Hue' }, { id: 2, city: 'Hanoi', age: 45 }];
    const d = new DMatrix(people, { featureNames: ['city', 'age'], featureTypes: { age: 'int' } });
    assert.deepEqual([d.featureNames, d.featureTypes, d.numCols], [['city', 'age'], ['c', 'int'], 2]);
    assert.deepEqual(d.categories, [['Hanoi', 'Hue'], null]);
    assert.throws(() => new DMatrix(people, { featureNames: ['town'] }), failure('ERR_FEATURE_MISMATCH', /lacks the features "town"/));
  });

  test('numbers in text are reported', () => {
    const seen: string[] = [];
    const previous = setWarningHandler((m) => void seen.push(m));
    try {
      new DMatrix({ columns: { a: ['0.5', '', '3'], b: ['x', '1', '2'], c: ['', '', ' '] } });
      assert.equal(seen.length, 1);
      assert.match(seen[0]!, /"a" holds numbers as text/);
      const zip = new DMatrix({ columns: { zip: ['10115', '80331'] } }, { featureTypes: { zip: 'c' }, label: [0, 1] });
      train({}, zip).booster.predict([{ zip: '10115' }]);
      assert.equal(seen.length, 1);
    } finally {
      setWarningHandler(previous);
    }
  });

  test('mistakes are explained', () => {
    const cases: [() => unknown, RegExp][] = [
      [() => new DMatrix([[1, 2], [3]]), /Row 0 has 2, row 1 has 1/],
      [() => new DMatrix([1, 2] as unknown as MatrixInput), /Row 0 is the number 1.*`\[\[1, 2, 3\]\]`/],
      [() => new DMatrix([['a' as unknown as number]]), /Row 0 holds the text "a" in column 0/],
      [() => new DMatrix({ data: [1, 2, 3], shape: [2, 2] }), /needs 4 values, received 3/],
      [() => new DMatrix({ data: [], shape: [-1, 2] }), /`shape` is the number of rows and columns/],
      [() => new DMatrix([[1, Infinity]]), /contains `Infinity`/],
      [() => new DMatrix([[1e39]]), /beyond single precision/],
      [() => new DMatrix('text' as unknown as MatrixInput), /Pass rows of numbers, records/],
      [() => new DMatrix({ columns: { a: [1], b: [1, 2] } }), /"a" has 1 values, "b" has 2/],
      [() => new DMatrix({ columns: { a: ['x', 1] } }), /"a" mixes strings/],
      [() => new DMatrix({ columns: { a: ['x'] } }, { featureTypes: { a: 'float' } }), /"a" has the type "float" and holds the text "x"/],
      [() => new DMatrix({ columns: { a: [new Date() as unknown as number] } }), /"a" holds a date/],
      [() => new DMatrix({ columns: { a: [1.5] } }, { featureTypes: ['c'] }), /strings or integers/],
      [() => new DMatrix([[1.5], [-2]], { featureTypes: ['c'] }), /Column 0 contains -2/],
      [() => new DMatrix([[1]], { featureTypes: ['number' as 'q'] }), /Unknown feature type "number"/],
      [() => new DMatrix([[1]], { featureTypes: [undefined as never] }), /Unknown feature type undefined/],
      [() => new DMatrix([{ a: 1 }], { featureTypes: [undefined as never] }), /Unknown feature type undefined/],
      [() => new DMatrix([[1, 2]], { featureTypes: ['q'] }), /Expected 2 feature types/],
      [() => new DMatrix([[1, 2]], { featureNames: ['a'] }), /has 2 columns, `featureNames` lists 1/],
      [() => new DMatrix([[1, 2]], { featureNames: ['a', 'a'] }), /must be unique/],
      [() => new DMatrix([[1]], { featureNames: [undefined as never] }), /received undefined/],
      [() => new DMatrix([[1]]).setFeatureNames(new Array<string>(1)), /received undefined/],
      [() => new DMatrix([[1]], { featureNames: ['a[0]'] }), /without "\["/],
      [() => new DMatrix({ format: 'csr', indptr: [0, 1], indices: [5], data: [1], shape: [1, 2] }), /index 5 lies outside/],
      [() => new DMatrix({ format: 'csr', indptr: [0, 2], indices: [1, 1], data: [1, 2], shape: [1, 2] }), /lists column 1 twice/],
      [() => new DMatrix({ format: 'csc', indptr: [0, 1, 3], indices: [0, 1, 1], data: [1, 2, 3], shape: [2, 2] }), /Row 1 lists column 1 twice/],
      [() => new DMatrix({ format: 'csr', indptr: [0, 1], indices: [0], data: [1], shape: [2, 2] }), /needs 3 entries/],
      [() => new DMatrix({ indptr: [0, 1], indices: [0], data: [1], shape: [1, 1] } as unknown as SparseInput), /`format` of sparse data is "csr"/],
      [() => new DMatrix({ columns: { a: [1] } }, { featureTypes: { b: 'c' } }), /"b"/],
      [() => new DMatrix({ columns: { a: [1] } }, { featureTypes: { a: 'int', b: 'c' } }), /"b"/],
      [() => new DMatrix([null as unknown as number[]]), /Row 0/],
      [() => new DMatrix({ columns: undefined } as unknown as MatrixInput), /columns/],
    ];
    for (const [run, message] of cases) assert.throws(run, failure('ERR_INVALID_DATA', message));
    assert.throws(() => new DMatrix([[1]], { missing: '?' as never }), failure('ERR_INVALID_PARAMETER', /`missing` is the number that marks missing values, received string/));
  });
});

describe('row information', () => {
  test('is readable and replaceable', () => {
    const d = new DMatrix(rows, { label: [0, 1, 0, 1], weight: [1, 2, 3], qid: [7, 7, 8, 9] });
    assert.deepEqual([...d.group!], [2, 1, 1]);
    assert.deepEqual([...d.weight!], [1, 2, 3]);
    d.set({ weight: null, qid: null, label: [[1, 2], [3, 4], [5, 6], [7, 8]] });
    assert.deepEqual([d.weight, d.group, d.numTargets], [null, null, 2]);
    assert.deepEqual([...d.label!], [1, 2, 3, 4, 5, 6, 7, 8]);
    d.set({ label: { data: [1, 0, 1, 0], shape: [4, 1] }, group: [4], baseMargin: [1, 2, 3, 4], featureWeights: [1, 2, 3] });
    assert.deepEqual([d.numTargets, ...d.group!, ...d.baseMargin!, ...d.featureWeights!], [1, 4, 1, 2, 3, 4, 1, 2, 3]);
    d.set({ labelLowerBound: [1, 1, 1, 1], labelUpperBound: [2, 2, Infinity, 2] });
    assert.equal(d.labelLowerBound![0], 1);
    assert.equal(d.labelUpperBound![2], Infinity);
  });

  test('takes columns of 64 bit integers', () => {
    const d = new DMatrix(rows, { label: BigInt64Array.of(0n, 1n, 0n, 1n), qid: BigInt64Array.of(7n, 7n, 2n ** 62n, 2n ** 62n + 1n) });
    assert.deepEqual([[...d.label!], [...d.group!]], [[0, 1, 0, 1], [2, 1, 1]]);
    d.set({ group: [1n, 3n], weight: null });
    assert.deepEqual([...d.group!], [1, 3]);
  });

  test('is a copy', () => {
    const d = new DMatrix(rows, { label: [0, 1, 0, 1] });
    const untouched = new Booster({ minChildWeight: 0 }).update(d).save('json');
    d.label![0] = 5;
    assert.equal(new Booster({ minChildWeight: 0 }).update(d).save('json'), untouched);
    assert.equal(d.label, d.label);
    d.set({ label: [1, 1, 1, 1] });
    assert.deepEqual([...d.label!], [1, 1, 1, 1]);
  });

  test('has to fit the data', () => {
    const d = new DMatrix(rows);
    const cases: [() => unknown, RegExp][] = [
      [() => d.set({ label: [1, 2] }), /`label` needs one entry for each of the 4 rows, received 2/],
      [() => d.set({ label: [1, 2, 3, NaN] }), /entry 3 is NaN/],
      [() => d.set({ label: ['a', 'b', 'c', 'd'] as unknown as number[] }), /`label` holds numbers, received "a"/],
      [() => d.set({ label: 'yes!' as unknown as number[] }), /must be an array of numbers/],
      [() => d.set({ weight: [1, 2, 3, -1] }), /at least 0, entry 3 is -1/],
      [() => d.set({ weight: [1, 1], group: [1, 1, 2] }), /each of the 3 query groups, received 2/],
      [() => d.set({ group: [1, 2] }), /cover 3 rows, the data has 4/],
      [() => d.set({ qid: [2, 1, 1, 1] }), /ascending order/],
      [() => d.set({ qid: [1, 1, NaN, 2] }), /`qid` holds numbers, entry 2/],
      [() => d.set({ qid: [1, 1, 1, 1], group: [4] }), /either by `group` or by `qid`/],
      [() => d.set({ labelLowerBound: [1, NaN, 2, 2] }), /`labelLowerBound` must be finite and at least 0, entry 1 is NaN/],
      [() => d.set({ labelUpperBound: [1, 2, 3, -1] }), /`labelUpperBound` must be at least 0, entry 3 is -1/],
      [() => d.set({ labelLowerBound: [1, 5, 2, 2], labelUpperBound: [1, 4, 2, Infinity] }), /row 1 ends at 4, before it starts at 5/],
      [() => d.set({ featureWeights: [1, -1, 1] }), /at least 0, entry 1 is -1/],
      [() => d.set({ labelLowerBound: [1] }), /`labelLowerBound` needs 4 entries, one per row/],
      [() => d.setFeatureNames(['a']), /Expected 3 feature names/],
    ];
    for (const [run, message] of cases) assert.throws(run, failure('ERR_INVALID_DATA', message));
  });

  test('changes are noticed by a model in training', () => {
    const { x, y } = problem();
    const d = new DMatrix(x, { label: y });
    const booster = new Booster().update(d);
    d.set({ weight: y.map((_, i) => 1 + (i % 3)) });
    booster.update(d);
    const other = new Booster().update(new DMatrix(x, { label: y }));
    other.update(new DMatrix(x, { label: y, weight: y.map((_, i) => 1 + (i % 3)) }));
    assert.equal(booster.save('json'), other.save('json'));
  });
});

test('slices keep the information of their rows', () => {
  const d = new DMatrix({ columns: { a: [1, 2, 3], b: ['x', 'y', 'x'] } }, { label: [[1, 2], [3, 4], [5, 6]], weight: [1, 2, 3] });
  const s = d.slice([2, 0, 2]);
  assert.deepEqual([...s.label!], [5, 6, 1, 2, 5, 6]);
  assert.deepEqual([...s.weight!], [3, 1, 3]);
  assert.deepEqual(s.categories, d.categories);
  assert.deepEqual(s.featureNames, ['a', 'b']);
  assert.throws(() => d.slice([3]), failure('ERR_INVALID_DATA', /Row 3 lies outside of the 3 rows/));
});

test('runs of rows preserve sparse gaps, repeated rows and multiple targets', () => {
  const source = [[1, 0, null], [null, null, null], [null, 7, 8], [9, null, 10]];
  const sparse = { format: 'csr', shape: [4, 3], indptr: [0, 2, 2, 4, 6],
    indices: [0, 1, 1, 2, 0, 2], data: [1, 0, 7, 8, 9, 10] } as const;
  const label = source.map((_, i) => [i, i + 5]);
  const order = [2, 3, 0, 1, 2, 2];
  for (const input of [source, sparse]) {
    const original = new DMatrix(input, { label, weight: [1, 2, 3, 4] });
    const subset = original.slice(Uint32Array.from(order));
    assert.deepEqual([...subset.label!], order.flatMap((i) => label[i]!));
    assert.deepEqual([...subset.weight!], order.map((i) => i + 1));
    assert.equal(subset.numPresent, 10);
    const before = datasetOf(original).table;
    const after = datasetOf(subset).table;
    assert.equal(after.kind, before.kind);
    if (after.kind === 'csr') {
      assert.deepEqual([...after.indptr], [0, 2, 4, 6, 6, 8, 10]);
      assert.deepEqual([...after.indices], [1, 2, 0, 2, 0, 1, 1, 2, 1, 2]);
      assert.deepEqual([...after.values], [7, 8, 9, 10, 1, 0, 7, 8, 7, 8]);
    } else if (after.kind === 'dense') {
      assert.deepEqual([...after.values], order.flatMap((i) => source[i]!.map((v) => v ?? NaN)));
    }
  }
});

test('slices take query groups as a whole', () => {
  const d = new DMatrix([[1], [2], [3], [4], [5]], { label: [0, 1, 0, 1, 2], group: [2, 3], weight: [4, 5] });
  const s = d.slice([2, 3, 4, 0, 1]);
  assert.deepEqual([[...s.group!], [...s.weight!], [...s.label!]], [[3, 2], [5, 4], [0, 1, 2, 0, 1]]);
  assert.throws(() => d.slice([0, 2]), failure('ERR_INVALID_DATA', /group/));
});

test('misspelled options are found', () => {
  const wrong = { labels: [1] } as unknown as MetaInfo;
  assert.throws(() => new DMatrix([[1]], wrong), failure('ERR_INVALID_PARAMETER', /no option `labels`\. Did you mean `label`/));
  for (const labels of [[1], new Float32Array(1), new Map([['label', [1]]]), new DMatrix([[1]])]) {
    assert.throws(() => new DMatrix([[1]], labels as object), failure('ERR_INVALID_PARAMETER', /are an object such as `{ label: … }`/));
  }
  assert.throws(() => new DMatrix([[1]]).set(wrong), failure('ERR_INVALID_PARAMETER', /`label`/));
});
