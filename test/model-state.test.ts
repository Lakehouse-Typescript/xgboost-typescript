import assert from 'node:assert/strict';
import test from 'node:test';
import { Booster, DMatrix, XGBClassifier } from '../src/index.ts';
import { fixed } from '../src/math/format.ts';

const rows = [[0], [1], [2], [3]];
const label = [0, 0, 1, 1];

test('loading a new objective refreshes cached margins before saving', () => {
  const data = new DMatrix(rows, { label });
  const a = new Booster({ baseScore: 0.3 }).update(data, 0);
  a.predict(data);
  const target = new Booster({ baseScore: 0.3, objective: 'binary:logistic' }).update(data, 0);
  a.loadConfig(target.saveConfig());
  const restored = Booster.load(a.save('json'));
  assert.deepEqual(a.predict(data), restored.predict(data));
  assert.deepEqual(a.predict(data, { outputMargin: true }), restored.predict(data, { outputMargin: true }));
});

test('update mode saves the active forest before the first refresh', () => {
  const data = new DMatrix(rows, { label });
  const a = new Booster().update(data, 0);
  a.setParams({ processType: 'update', updater: 'refresh' });
  assert.deepEqual(Booster.load(a.save('json')).predict(data), a.predict(data));
  a.update(data, 0);
  assert.deepEqual(Booster.load(a.save('json')).predict(data), a.predict(data));
});

test('an objective requested in a callback survives until the next fit', () => {
  let first = true;
  const model = new XGBClassifier({ nEstimators: 1, callbacks: [{
    beforeTraining() {
      if (first) model.setParams({ objective: 'binary:logitraw' });
      first = false;
    },
  }] });
  model.fit(rows, label);
  assert.equal(model.booster.objective, 'binary:logistic');
  model.fit(rows, label);
  assert.equal(model.booster.objective, 'binary:logitraw');
});

test('unit weights still contribute after a large class weight', () => {
  const predict = (at: number) => {
    const weight = new Array<number>(1026).fill(1);
    weight[at] = weight[1025] = 2 ** 24;
    const data = new DMatrix(weight.map(() => [1]), { label: weight.map((_, i) => Number(i === 1025)), weight });
    const model = new Booster({ objective: 'multi:softprob', numClass: 2, learningRate: 0 }).update(data, 0);
    return model.predict([[1]])[0]!;
  };
  assert.ok(predict(0) > 0.5);
  assert.equal(predict(0), predict(1024));
});

test('zero decimal places round ties to even', () => {
  assert.deepEqual([0.5, 1.5, 2.5, -2.5, 3.5, 1e21].map((x) => fixed(x, 0)), ['0', '2', '2', '-2', '4', '1000000000000000000000']);
});
