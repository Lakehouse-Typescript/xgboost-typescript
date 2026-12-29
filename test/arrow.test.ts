import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Booster, DMatrix, QuantileDMatrix, train, type ArrowTableInput } from '../src/index.ts';
import { datasetOf } from '../src/api/dmatrix.ts';
import { failure } from './support/data.ts';

function batch(columns: Record<string, readonly unknown[]>, types: Record<string, unknown> = {}): ArrowTableInput {
  const names = Object.keys(columns);
  return {
    numRows: columns[names[0]!]!.length,
    schema: { fields: names.map((name) => ({ name, type: types[name] })) },
    getChildAt(i) {
      const values = columns[names[i]!]!;
      return { length: values.length, get: (row) => values[row] };
    },
  };
}

test('Arrow projection reads selected cells once, applies decimal scales and keeps metadata separate', () => {
  const decimal = { kind: 'decimal', scale: 2 };
  const columns = {
    id: [9007199254740993n, 9007199254740994n, 9007199254740995n],
    city: ['Zürich', null, 'Lima'],
    target: [false, true, false],
    price: [1234n, null, -100n],
    count: [16777217n, 16777216n, null],
    weight: [100n, 250n, 0n],
  };
  const source = batch(columns, { price: { kind: 'runEndEncoded', fields: [{ type: 'int32' }, { type: decimal }] }, weight: decimal });
  const reads = new Set<string>();
  const table = {
    ...source,
    getChildAt(index: number) {
      assert.notEqual(index, 0, 'unselected id');
      const vector = source.getChildAt(index)!;
      return { get(row: number) {
        const key = `${index}/${row}`;
        assert.ok(!reads.has(key), key);
        reads.add(key);
        return vector.get(row);
      } };
    },
  };
  const d = DMatrix.fromArrow(table, {
    features: ['price', 'city', 'count'], label: 'target', weight: 'weight', missing: -1, featureTypes: { count: 'c' },
  });
  assert.equal(reads.size, 15);
  assert.deepEqual(d.featureNames, ['price', 'city', 'count']);
  assert.deepEqual(d.featureTypes, ['float', 'c', 'c']);
  assert.deepEqual(d.categories, [null, ['Lima', 'Zürich'], [16777216, 16777217]]);
  assert.deepEqual(datasetOf(d).table.values, Float32Array.of(12.34, 1, 1, NaN, NaN, 0, NaN, 0, NaN));
  assert.deepEqual(d.label, Float32Array.of(0, 1, 0));
  assert.deepEqual(d.weight, Float32Array.of(1, 2.5, 0));
});

test('Arrow defaults follow schema order and carry categorical and boolean types through empty slices', () => {
  for (const empty of [[], [null, null]]) {
    const table = batch({ city: empty, sale: empty, price: empty }, { city: 'largeUtf8', sale: 'bool', price: 'float32' });
    const d = DMatrix.fromArrow(table);
    assert.deepEqual(d.featureTypes, ['c', 'i', 'float']);
    assert.deepEqual(d.categories, [[], null, null]);
    assert.equal(d.numPresent, 0);
  }
  const table = batch({ city: ['A', 'B'], y: [1, 0], price: [5, 6], w: [1, 1] });
  const q: QuantileDMatrix = QuantileDMatrix.fromArrow(table, { label: 'y', weight: 'w' });
  assert.ok(q instanceof QuantileDMatrix);
  assert.deepEqual(q.featureNames, ['city', 'price']);
  assert.deepEqual(q.label, Float32Array.of(1, 0));
});

test('Arrow projection checks roles and field names before opening vectors', () => {
  const table = { ...batch({ x: [1], y: [1], w: [1] }), getChildAt: () => assert.fail('unexpected vector read') };
  assert.throws(() => DMatrix.fromArrow(table, { label: 't' }), /Unknown Arrow label column "t"/);
  assert.throws(() => DMatrix.fromArrow(table, { label: 'y', weight: 'y' }), /separate Arrow columns/);
  assert.throws(() => DMatrix.fromArrow(table, { features: ['x', 'w'], weight: 'w' }), /also selected/);
  assert.throws(() => DMatrix.fromArrow(table, { features: ['y'], label: 'y' }), /also selected/);
  assert.throws(() => DMatrix.fromArrow(table, { features: ['x', 'x'] }), /must be unique/);
  assert.throws(() => DMatrix.fromArrow(table, { features: ['z'], label: 'y' }), failure('ERR_FEATURE_MISMATCH', /"z"/));
  assert.throws(() => DMatrix.fromArrow(table, { features: [] }), /at least one feature/);
  assert.throws(() => DMatrix.fromArrow(table, { label: 1 } as never), /label.*string/);
  assert.throws(() => DMatrix.fromArrow(table, { labels: 'y' } as never), /no option.*labels/);
  assert.throws(() => DMatrix.fromArrow({} as ArrowTableInput), /Arrow table/);
});

test('Arrow integer safety and metadata validation apply only to selected columns', () => {
  for (const bad of [9007199254740993n, -9007199254740992n, 18446744073709551615n]) {
    const table = batch({ x: [1], id: [bad] });
    assert.equal(DMatrix.fromArrow(table, { features: ['x'] }).numPresent, 1);
    assert.throws(() => new DMatrix(table), /"id".*row 0.*safe integer/);
    assert.throws(() => DMatrix.fromArrow(table, { label: 'id' }), /safe integer/);
    assert.throws(() => DMatrix.fromArrow(table, { weight: 'id' }), /safe integer/);
  }
  for (const value of [null, undefined, '12', Infinity, NaN]) {
    assert.throws(() => DMatrix.fromArrow(batch({ x: [0], y: [value] }), { label: 'y' }), failure('ERR_INVALID_DATA', /number|finite/));
  }
  assert.throws(() => DMatrix.fromArrow(batch({ x: [0], w: [-1] }), { weight: 'w' }), /weight/);
  assert.throws(() => DMatrix.fromArrow(batch({ x: [0], w: [] }), { weight: 'w' }), /has 0 values/);
  const scaled = batch({ x: [12345678901234567890n] }, { x: { kind: 'decimal', scale: 18 } });
  assert.deepEqual(datasetOf(DMatrix.fromArrow(scaled)).table.values, Float32Array.of(12.34567890123456789));
});

test('temporal Arrow fields need a consistent numeric unit only when selected', () => {
  const stamp = { kind: 'timestamp', unit: 'us', timezone: 'UTC' };
  const model = train({}, new DMatrix({ columns: { at: [1, 2] } }, { label: [0, 1] }), { numBoostRound: 1 }).booster;
  for (const type of [
    'date32', 'date64', stamp, { kind: 'time', unit: 'ms' }, { kind: 'duration' }, { kind: 'interval' },
    { kind: 'runEndEncoded', fields: [{ type: 'int32' }, { type: stamp }] },
    { kind: 'Dictionary', value: { kind: 'RunEndEncoded', values: { type: { kind: 'Time64' } } } },
    { [Symbol.toStringTag]: 'Dictionary', dictionary: { [Symbol.toStringTag]: 'Date' } },
  ]) {
    const source = batch({ x: [0, 1], at: [null, 1767225600000000n] }, { at: type });
    const table = { ...source, getChildAt(i: number) {
      assert.equal(i, 0, 'temporal vectors stay unopened');
      return source.getChildAt(i);
    } };
    assert.equal(DMatrix.fromArrow(table, { features: ['x'] }).numPresent, 2);
    const temporal = failure('ERR_INVALID_DATA', /"at".*temporal.*Convert.*consistent unit/);
    assert.throws(() => DMatrix.fromArrow(table, { features: ['at'] }), temporal);
    assert.throws(() => DMatrix.fromArrow(table, { label: 'at' }), temporal);
    assert.throws(() => DMatrix.fromArrow(table, { weight: 'at' }), temporal);
    assert.throws(() => model.predict(table), temporal);
  }
});

test('models preserve named Arrow features and category meanings across JSON and UBJSON', () => {
  const city = ['B', 'A', null, 'A', 'B', 'B', 'A', null];
  const x = city.map(() => 1);
  const y = city.map((v) => Number(v === 'B'));
  const table = batch({ x, y, city }, { city: 'utf8' });
  const features = ['city', 'x'];
  const d = DMatrix.fromArrow(table, { features, label: 'y' });
  const params = { maxDepth: 2, minChildWeight: 0 };
  const fit = (d: DMatrix) => train(params, d, { numBoostRound: 4 }).booster;
  const model = fit(d);
  assert.equal(model.save('json'), fit(new DMatrix({ columns: { city, x } }, { label: y })).save('json'));
  const expected = [...model.predict(d)];
  assert.notEqual(expected[0], expected[1]);
  const subset = batch({ x: [1], city: ['B'] });
  const blank = batch({ x: [1], city: [null] }, { city: 'utf8' });
  const unseen = batch({ x: [1], city: ['C'] });
  for (const saved of [model.save(), model.save('json')]) {
    const loaded = Booster.load(saved);
    assert.deepEqual(loaded.featureNames, features);
    assert.deepEqual(loaded.categories, [['A', 'B'], null]);
    assert.deepEqual([...loaded.predict(table)], expected);
    assert.deepEqual([...loaded.predict(DMatrix.fromArrow(subset, { features }))], [expected[0]]);
    assert.deepEqual([...loaded.predict(DMatrix.fromArrow(blank, { features }))], [expected[2]]);
    assert.throws(() => loaded.predict(DMatrix.fromArrow(table, { label: 'y' })), failure('ERR_FEATURE_MISMATCH', /order/));
    assert.throws(() => loaded.predict(unseen), failure('ERR_FEATURE_MISMATCH', /absent/));
    assert.deepEqual([...loaded.predict(DMatrix.fromArrow(unseen, { features, unknownCategories: 'missing' }))], [expected[2]]);
  }
});
