/** Run after building the package, with arrow-typescript installed. */
import assert from 'node:assert/strict';
import { decimal, dictionaryFromArray, recordBatchFromArrays, Table, tableFromIPC, tableToIPC, timestamp, vectorFromArray } from 'arrow-typescript';
import { Booster, DMatrix, train } from 'xgboost-typescript';

function batch(cities, prices, labels) {
  return recordBatchFromArrays({
    id: vectorFromArray(cities.map((_, i) => 9007199254740993n + BigInt(i)), 'int64'),
    created: vectorFromArray(cities.map((_, i) => 1767225600000n + BigInt(i)), timestamp('ms', 'UTC')),
    city: dictionaryFromArray(cities),
    price: vectorFromArray(prices, decimal(20, 2)),
    sold: vectorFromArray(labels, 'bool'),
  });
}

// Each batch assigns its own dictionary codes. The slices begin at nonzero validity offsets.
const a = batch(['Lima', 'Oslo', null, 'Lima'], [0n, 975n, 1200n, null], [false, true, false, false]);
const b = batch(['Oslo', 'Lima', 'Oslo', null], [1234n, 1200n, 975n, 0n], [true, false, true, false]);
const table = new Table(a.schema, [a, b]).slice(1, 7);
assert.throws(() => DMatrix.fromArrow(table, { features: ['created'] }), /consistent unit/);
const data = DMatrix.fromArrow(table, { features: ['price', 'city'], label: 'sold' });
const reference = new DMatrix({
  columns: { price: [9.75, 12, null, 12.34, 12, 9.75], city: ['Oslo', null, 'Lima', 'Oslo', 'Lima', 'Oslo'] },
}, { label: [1, 0, 0, 1, 0, 1] });
const fit = (d) => train({ minChildWeight: 0 }, d, { numBoostRound: 4 }).booster;
const model = fit(data);
assert.equal(model.save('json'), fit(reference).save('json'));
const restored = Booster.load(model.save());
const expected = [...model.predict(reference)];
assert.deepEqual([...restored.predict(b.slice(1, 3))], expected.slice(4));
for (const format of ['stream', 'file']) {
  const decoded = tableFromIPC(tableToIPC(table, format, { dictionaryColumns: ['city'] }));
  const scored = DMatrix.fromArrow(decoded, { features: restored.featureNames });
  assert.deepEqual([...restored.predict(scored)], expected);
  assert.deepEqual([...restored.predict(decoded)], expected);
}
