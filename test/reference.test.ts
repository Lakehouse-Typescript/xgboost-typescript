/** Compares with runs recorded from XGBoost 3.5.0: every bit of models, predictions and scores. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { describe, test } from 'node:test';
import { Booster, DMatrix, setWarningHandler } from '../src/index.ts';
import { compareApi } from './support/api.ts';
import { compareBatches } from './support/batches.ts';
import { compareCore } from './support/core.ts';
import { recorded } from './support/fixtures.ts';
import { bytes, Differences, floats } from './support/text.ts';
import { compareUpdates } from './support/updates.ts';

setWarningHandler(null);

for (const name of ['core', 'large', 'wide', 'diverged', 'evicted', 'linear']) {
  describe(`${name} training runs`, () => {
    for (const c of recorded(name)) {
      const params = Object.fromEntries(c.params);
      test(`${c.id} ${params.objective}`, () => assert.deepEqual(compareCore(c).differences, []));
    }
  });
}

describe('training data in batches', () => {
  for (const c of recorded('batches')) {
    const { objective } = Object.fromEntries(c.params);
    test(`${c.id} ${objective}, ${c.validation}`, async () => assert.deepEqual((await compareBatches(c)).differences, []));
  }
});

describe('programs of the Python package', () => {
  for (const c of recorded('api')) {
    test(`${c.id} ${c.kind} ${c.params.objective}`, () => assert.deepEqual(compareApi(c), []));
  }
});

describe('updater sequences, updated models and dropout', () => {
  for (const c of recorded('updates')) {
    test(`${c.id} ${c.update?.updater ?? c.params.updater ?? c.kind}`, () => assert.deepEqual(compareUpdates(c).differences, []));
  }
});

describe('models saved by earlier versions of XGBoost', () => {
  for (const c of recorded('models')) {
    test(c.id, () => {
      const booster = Booster.load(c.id.endsWith('.ubj') ? bytes(c.model) : c.model);
      const data = floats(c.x as string);
      const x = new DMatrix(
        { data, shape: [c.rows, data.length / c.rows] },
        { featureNames: booster.featureNames, featureTypes: booster.featureTypes ?? c.types },
      );
      const out = new Differences();
      out.numbers('value', booster.predict(x), floats(c.value as string));
      out.numbers('margin', booster.predict(x, { outputMargin: true }), floats(c.margin as string));
      if (c.leaf) out.numbers('leaf', booster.predictLeaf(x), floats(c.leaf as string));
      if (c.resaved) out.text('saved again', createHash('sha256').update(booster.save('json')).digest('hex'), c.resaved);
      assert.deepEqual(out.list, []);
    });
  }
});
