import assert from 'node:assert/strict';
import test from 'node:test';
import { Prediction } from '../src/api/prediction.ts';

test('prediction coordinates must identify a single cell', () => {
  const p = new Prediction(Float32Array.of(1, 2, 3, 4), [2, 2]);
  assert.equal(p.get(1, 0), 3);
  assert.equal(p.get(0.5, 0), undefined);
  assert.equal(p.get(1), undefined);
  assert.equal(p.get(1, 0, 0), undefined);
  assert.equal(p.get(0, NaN), undefined);
});

test('rows share storage while nested arrays copy an offset view', () => {
  const values = Float32Array.of(9, 1, 2, 3, 4, 9);
  const p = new Prediction(values.subarray(1, 5), [2, 1, 2]);
  const copy = p.toArray(3);
  const rows = p.rows();
  assert.deepEqual(rows, [p.row(0), p.row(1)]);
  rows[1]![0] = 8;
  assert.equal(values[3], 8);
  assert.deepEqual(copy, [[[1, 2]], [[3, 4]]]);
  assert.deepEqual(new Prediction(new Float32Array(0), [2, 0]).toArray(), [[], []]);
});
