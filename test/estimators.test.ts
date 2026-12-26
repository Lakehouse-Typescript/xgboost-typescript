import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import {
  Booster,
  checkpoint,
  DMatrix,
  fromPythonParams,
  train,
  setWarningHandler,
  XGBClassifier,
  XGBRanker,
  XGBRegressor,
  type ClassifierParams,
  type EstimatorParams,
  type RankerParams,
  type RankFitOptions,
} from '../src/index.ts';
import { failure, matrix, problem } from './support/data.ts';

const { x, y, label } = problem();
const other = problem(100, 2);

describe('XGBRegressor', () => {
  test('a trained model changes to an objective with parameters it already has', () => {
    for (const [name, objective] of [['quantileAlpha', 'reg:quantileerror'], ['expectileAlpha', 'reg:expectileerror']] as const) {
      const previous = setWarningHandler(null);
      try {
        const m = new XGBRegressor({ nEstimators: 2, [name]: 0.3 }).fit(x, y).setParams({ objective });
        assert.equal(m.booster.objective, objective);
        const fresh = new XGBRegressor({ nEstimators: 2, [name]: 0.3, objective }).fit(x, y);
        assert.deepEqual(m.fit(x, y).booster.save(), fresh.booster.save());
      } finally {
        setWarningHandler(previous);
      }
    }
    // The default is for the next training.
    const kept = new XGBRegressor({ nEstimators: 1, objective: 'reg:absoluteerror' }).fit(x, y).setParams({ objective: undefined });
    assert.deepEqual([kept.booster.objective, kept.params.objective], ['reg:absoluteerror', 'reg:squarederror']);
    const m = new XGBClassifier({ nEstimators: 1 }).fit(x, x.map((_, i) => i % 2));
    assert.throws(() => m.setParams({ objective: 'multi:softprob' }), failure('ERR_INVALID_PARAMETER', /The trained model cannot change its objective this way, a new estimator may\./));
    assert.throws(() => m.setParams({ baseScore: NaN }), (e: Error) => !e.message.includes('trained model'));
    assert.equal(m.params.objective, 'binary:logistic');
    // The number of classes is that of the labels.
    const five = new XGBClassifier({ nEstimators: 1, numClass: 5 }).fit(x, x.map((_, i) => i % 3));
    assert.equal(five.setParams({ objective: 'multi:softmax' }).booster.numClasses, 3);
  });

  test('fits, predicts and scores', () => {
    const m = new XGBRegressor({ nEstimators: 20, maxDepth: 3 }).fit(x, y);
    assert.equal(m.booster.save('json'), train({ maxDepth: 3 }, matrix(), { numBoostRound: 20 }).booster.save('json'));
    assert.ok(m.score(other.x, other.y) > 0.9);
    assert.equal(m.featureImportances.length, 3);
    assert.ok(Math.abs(m.featureImportances.reduce((a, v) => a + v) - 1) < 1e-6);
    assert.deepEqual([...m.predictMargin(x)], [...m.predict(x)]);
    assert.deepEqual(m.apply(x).shape, [200, 20]);
  });

  test('takes several targets', () => {
    const targets = y.map((v) => [v, -v]);
    const m = new XGBRegressor({ nEstimators: 20 }).fit(x, targets);
    assert.deepEqual(m.predict(x).shape, [200, 2]);
    assert.ok(m.score(x, targets) > 0.95);
  });

  test('stops early and predicts with the best round', () => {
    const m = new XGBRegressor({ nEstimators: 500, learningRate: 0.5, earlyStoppingRounds: 3 });
    m.fit(x, y, { evalSet: [{ x, y }, { x: other.x, y: other.y }] });
    const best = m.bestIteration!;
    assert.ok(best < 499);
    assert.deepEqual(Object.keys(m.evalsResult), ['validation_0', 'validation_1']);
    assert.equal(m.bestScore, m.evalsResult.validation_1!.rmse![best]);
    assert.deepEqual([...m.predict(x)], [...m.booster.predict(x, { iterationRange: [0, best + 1] })]);
    const margins = m.predictMargin(x);
    m.predictContributions(x).rows().forEach((row, i) => assert.ok(Math.abs(row.reduce((a, v) => a + v) - margins[i]!) < 1e-5));
    m.predictInteractions(x).rows().forEach((row, i) => assert.ok(Math.abs(row.reduce((a, v) => a + v) - margins[i]!) < 1e-5));
    assert.deepEqual(m.predictContributions(x, { approximate: true }).shape, [200, 4]);
  });

  test('matches evaluation sets by name', () => {
    const rows = x.map(([a, b, c], i) => ({ id: i, a, b, c, kind: i % 2 ? 'odd' : 'even' }));
    const m = new XGBRegressor({ nEstimators: 5, featureNames: ['a', 'b', 'kind'] });
    const turned = rows.map(({ a, b, kind, id }) => ({ kind, more: id, b, a }));
    m.fit(rows, y, { evalSet: [{ x: rows, y }, { x: turned, y }, { x: turned.map((r) => ({ ...r, kind: null })), y }] });
    assert.deepEqual(m.featureNames, ['a', 'b', 'kind']);
    assert.deepEqual(m.evalsResult['validation_1'], m.evalsResult['validation_0']);
    assert.equal(m.evalsResult['validation_2']!.rmse!.length, 5);
    assert.throws(() => m.fit(rows, y, { evalSet: [{ x: [{ a: 1 }], y: [1] }] }), failure('ERR_FEATURE_MISMATCH', /lacks the features "b", "kind"/));
  });

  test('takes new categories as missing values when asked to', () => {
    const rows = x.map(([a], i) => ({ a, city: ['Hue', 'Hanoi'][i % 2]! }));
    const elsewhere = [{ a: 1, city: 'Paris' }];
    const m = new XGBRegressor({ nEstimators: 5, unknownCategories: 'missing' });
    m.fit(rows, y, { evalSet: [{ x: elsewhere, y: [1] }] });
    assert.deepEqual(m.categories, [null, ['Hanoi', 'Hue']]);
    assert.deepEqual([...m.predict(elsewhere)], [...m.predict([{ a: 1, city: null }])]);
    assert.throws(() => XGBRegressor.load(m.save()).predict(elsewhere), failure('ERR_FEATURE_MISMATCH', /Paris/));
    assert.equal(XGBRegressor.load(m.save(), { unknownCategories: 'missing' }).predict(elsewhere).length, 1);
  });

  test('says what is missing', () => {
    const m = new XGBRegressor();
    assert.equal(m.isFitted, false);
    assert.throws(() => m.predict(x), failure('ERR_NOT_FITTED', /Call `fit`/));
    const eager = new XGBRegressor({ earlyStoppingRounds: 3 });
    assert.throws(() => eager.fit(x, y), failure('ERR_INVALID_PARAMETER', /needs an `evalSet` in the options of `fit`/));
    assert.throws(() => m.fit(x, y).evalsResult, failure('ERR_NOT_FITTED', /`evalSet`/));
    assert.throws(() => new XGBRegressor().fit(x, [1, 2]), failure('ERR_INVALID_DATA', /`label` needs one entry for each of the 200 rows/));
    assert.throws(() => new XGBClassifier().classes, failure('ERR_NOT_FITTED', /Call `fit`/));
  });

  test('checks parameters and options at once', () => {
    assert.throws(() => new XGBRegressor({ maxDepth: -1 }), failure('ERR_INVALID_PARAMETER', /`maxDepth`/));
    assert.throws(() => new XGBRegressor({ nEstimator: 3 } as EstimatorParams), failure('ERR_INVALID_PARAMETER', /`nEstimators`/));
    const m = new XGBRegressor({ nEstimators: 2 }).fit(x, y);
    assert.throws(() => m.setParams({ maxDepth: -1 }), failure('ERR_INVALID_PARAMETER', /`maxDepth`/));
    assert.equal(m.params.maxDepth, undefined);
    assert.throws(() => m.fit(x, y, { evalset: [] } as object), failure('ERR_INVALID_PARAMETER', /`evalSet`/));
    assert.throws(() => m.fit(x, y, { evalSet: { x, y } as never }), failure('ERR_INVALID_PARAMETER', /`evalSet` is an array/));
    assert.throws(() => m.fit(x, y, { evalSet: [[x, y]] as never }), failure('ERR_INVALID_DATA', /`\{ x, y \}`/));
    const misspelled = { evalSet: [{ x, y, sampleWeights: y }] } as object;
    assert.throws(() => m.fit(x, y, misspelled), failure('ERR_INVALID_PARAMETER', /`evalSet` has no option `sampleWeights`.*`sampleWeight`/));
    assert.throws(() => m.fit(x, y, { verbose: 1.5 }), failure('ERR_INVALID_PARAMETER', /`verbose` is a boolean or the number of rounds between two lines, received 1.5/));
    assert.throws(() => m.fit(matrix() as never, y), failure('ERR_INVALID_DATA', /take the rows themselves. A `DMatrix` goes to `train`/));
    assert.throws(() => m.predict(matrix(), { baseMargin: y }), failure('ERR_INVALID_PARAMETER', /`baseMargin` tells how to read rows/));
    assert.throws(() => new XGBRegressor({ nEstimators: -3 }), failure('ERR_INVALID_PARAMETER', /`nEstimators` is a whole number of at least 0, received -3/));
    for (const Model of [XGBRegressor, XGBClassifier, XGBRanker]) {
      assert.throws(() => new Model([] as object), failure('ERR_INVALID_PARAMETER', /Parameters are an object.*received an array/));
    }
    assert.throws(() => new XGBRegressor({ objective: 1 as never }), failure('ERR_INVALID_PARAMETER', /`objective` expects a string/));
    assert.throws(() => new XGBRanker({ objective: 1 as never }), failure('ERR_INVALID_PARAMETER', /works with the objectives `rank:ndcg`/));
    assert.throws(() => new XGBRegressor({ earlyStoppingRounds: 2.5 }), failure('ERR_INVALID_PARAMETER', /`earlyStoppingRounds` is a whole number/));
    assert.throws(() => m.fit(x, y, { featureNames: ['a', 'b', 'c'] } as object), failure('ERR_INVALID_PARAMETER', /`featureNames` is a parameter of the constructor/));
    assert.throws(() => m.predict(x, { missing: 0 } as object), failure('ERR_INVALID_PARAMETER', /parameter of the constructor/));
    assert.throws(() => m.predict(x, null as unknown as object), failure('ERR_INVALID_PARAMETER', /options of `predict` are an object/));
    assert.throws(
      () => m.predictContributions(x, { aproximate: true } as object),
      failure('ERR_INVALID_PARAMETER', /`predictContributions` has no option `aproximate`.*`approximate`/),
    );
    assert.throws(() => new XGBRegressor({ customObjective: 'abc' as never }), failure('ERR_INVALID_PARAMETER', /`customObjective` is a function, received "abc"/));
    assert.throws(() => new XGBRegressor({ callbacks: 5 as never }), failure('ERR_INVALID_PARAMETER', /`callbacks` is an array/));
  });

  test('explains names from Python and from `train`', () => {
    const cases: [string, RegExp][] = [
      ['n_estimators', /Did you mean `nEstimators`/],
      ['early_stopping_rounds', /Did you mean `earlyStoppingRounds`/],
      ['max_depth', /Did you mean `maxDepth`/],
      ['numBoostRound', /Estimators call it `nEstimators`/],
      ['evals', /`evalSet` in the options of `fit`/],
      ['eval_set', /an option of `fit`/],
      ['enable_categorical', /categorical without it/],
    ];
    for (const [name, message] of cases) assert.throws(() => new XGBRegressor({ [name]: 5 }), failure('ERR_INVALID_PARAMETER', message));
    const late = { early_stopping_rounds: 5 } as object;
    assert.throws(() => new XGBRegressor().fit(x, y, late), failure('ERR_INVALID_PARAMETER', /`earlyStoppingRounds` is a parameter of the constructor/));
  });

  test('parameters change through `setParams` alone', () => {
    const given = { maxDepth: 3 };
    const m = new XGBRegressor(given);
    assert.throws(() => ((m.params as EstimatorParams).maxDepth = 9), TypeError);
    given.maxDepth = 9;
    assert.equal(m.params.maxDepth, 3);
    assert.equal(m.setParams({ maxDepth: 4 }).params.maxDepth, 4);
    assert.deepEqual(Object.keys(m).filter((k) => k === 'settings'), []);
  });

  test('scores need matching labels', () => {
    const m = new XGBRegressor({ nEstimators: 2 }).fit(x, y);
    assert.throws(() => m.score(x, y.slice(1)), failure('ERR_INVALID_DATA', /each of the 200 rows/));
    assert.throws(() => m.score(x, undefined as unknown as number[]), failure('ERR_INVALID_DATA', /labels, its second argument/));
    assert.throws(() => m.score([], []), failure('ERR_INVALID_DATA', /at least one row/));
    assert.throws(() => m.score(x, y, [1]), failure('ERR_INVALID_DATA', /`sampleWeight` needs one entry/));
    const quantiles = new XGBRegressor({ objective: 'reg:quantileerror', quantileAlpha: [0.1, 0.9], nEstimators: 2 }).fit(x, y);
    assert.throws(() => quantiles.score(x, y), failure('ERR_INVALID_DATA', /predicts 2 values per row, the labels have 1/));
  });

  test('decimal weights keep constant targets at zero variance', () => {
    const rows = [[0], [1], [2], [3]];
    const weights = [0, 0.1, 0.2, 0.3];
    const m = new XGBRegressor({ nEstimators: 0, baseScore: 1 }).fit(rows, [0, 1, 2, 3]);
    assert.equal(m.score(rows, [99, 3, 3, 3], weights), 0);
    assert.equal(m.score(rows, [99, 1, 1, 1], weights), 1);
    const targets = [[99, 99], [3, 1], [3, 1], [3, 1]];
    const both = new XGBRegressor({ nEstimators: 0, baseScore: [1, 1] }).fit(rows, targets);
    assert.equal(both.score(rows, targets, weights), 0.5);
  });

  test('stops early on an own metric', () => {
    const own = { nEstimators: 20, earlyStoppingRounds: 2, customMetrics: { flat: () => 1 } };
    const options = { evalSet: [{ x, y }] };
    assert.throws(() => new XGBRegressor(own).fit(x, y, options), failure('ERR_INVALID_PARAMETER', /`maximize`/));
    assert.equal(new XGBRegressor({ ...own, maximize: true }).fit(x, y, options).bestIteration, 0);
  });

  test('continues from another model', () => {
    const a = new XGBRegressor({ nEstimators: 5 }).fit(x, y);
    const b = new XGBRegressor({ nEstimators: 5 }).fit(x, y, { xgbModel: a });
    assert.equal(b.booster.save('json'), new XGBRegressor({ nEstimators: 10 }).fit(x, y).booster.save('json'));
  });
});

describe('XGBClassifier', () => {
  const names = y.map((v) => (v < -1 ? 'low' : v < 1 ? 'mid' : 'high'));

  test('an objective of your own stays for every number of classes', () => {
    const two = x.map((_, i) => i % 2);
    const three = x.map((_, i) => i % 3);
    const m = new XGBClassifier({ nEstimators: 1 }).fit(x, three);
    assert.equal(m.fit(x, two).booster.objective, 'binary:logistic');
    m.fit(x, three);
    assert.equal(m.setParams({ maxDepth: 2 }).fit(x, two).booster.objective, 'binary:logistic');
    m.fit(x, three);
    assert.equal(m.setParams({ objective: 'multi:softprob' }).fit(x, two).booster.objective, 'multi:softprob');
  });

  test('returns labels in the form they came', () => {
    const text = new XGBClassifier<'low' | 'mid' | 'high'>({ nEstimators: 20 }).fit(x, names as ('low' | 'mid' | 'high')[]);
    assert.deepEqual(text.classes, ['high', 'low', 'mid']);
    assert.ok(text.score(x, names as ('low' | 'mid' | 'high')[]) > 0.95);
    assert.deepEqual(text.predictProba(x).shape, [200, 3]);
    const yes = new XGBClassifier<boolean>({ nEstimators: 20 }).fit(x, label.map(Boolean));
    assert.deepEqual([yes.classes, typeof yes.predict(x)[0]], [[false, true], 'boolean']);
    const numbers = new XGBClassifier({ nEstimators: 20 }).fit(x, label.map((v) => (v ? 7 : -7)));
    assert.deepEqual([...new Set(numbers.predict(x))].sort(), [-7, 7]);
  });

  test('gives probabilities of both classes', () => {
    const m = new XGBClassifier({ nEstimators: 5 }).fit(x, label);
    const p = m.predictProba(x);
    assert.deepEqual(p.shape, [200, 2]);
    assert.ok(Math.abs(p.get(0, 0)! + p.get(0, 1)! - 1) < 1e-6);
    assert.equal(p.get(0, 1), m.booster.predict(x)[0]);
    const soft = new XGBClassifier<string>({ objective: 'multi:softmax', nEstimators: 5 }).fit(x, names);
    assert.ok(Math.abs(soft.predictProba(x).row(0).reduce((a, v) => a + v) - 1) < 1e-6);
  });

  test('an explicit threshold uses probabilities and keeps the first class on ties', () => {
    const rows = [[0], [1], [2], [3]];
    const labels = ['no', 'no', 'yes', 'yes'];
    const baseMargin = [-0.1, 0, 0.1, 0.5];
    const raw = new XGBClassifier<string>({ objective: 'binary:logitraw', nEstimators: 0 }).fit(rows, labels);
    for (const m of [raw, XGBClassifier.load<string>(raw.save()), XGBClassifier.load<string>(raw.save('json'))]) {
      assert.deepEqual(m.predict(rows, { baseMargin }), ['no', 'no', 'no', 'no']);
      assert.deepEqual(m.predict(rows, { baseMargin, threshold: 0.5 }), labels);
      assert.equal(m.score(rows, labels, [1, 2, 3, 4], { baseMargin, threshold: 0.5 }), 1);
      const data = new DMatrix(rows, { baseMargin });
      const p = m.predictProba(data);
      for (const threshold of [0, p.get(2, 1)!, 0.6, 1]) {
        assert.deepEqual(m.predict(data, { threshold }), p.toArray().map((row) => row[1]! > threshold ? 'yes' : 'no'));
      }
    }
    for (const threshold of [-1, 1.1, NaN, Infinity, '0.5' as never]) {
      assert.throws(() => raw.predict(rows, { threshold }), failure('ERR_INVALID_PARAMETER', /threshold/));
    }
    const multi = new XGBClassifier<string>({ nEstimators: 1 }).fit(x, names);
    assert.throws(() => multi.predict(x, { threshold: 0.5 }), failure('ERR_INVALID_PARAMETER', /two classes/));
    assert.throws(() => raw.predictProba(rows, { threshold: 0.5 } as object), failure('ERR_INVALID_PARAMETER', /threshold/));
  });

  test('two labels determine the output width even with explicit multiclass parameters', () => {
    for (const objective of ['multi:softprob', 'multi:softmax'] as const) {
      const m = new XGBClassifier({ objective, numClass: 5, nEstimators: 2 }).fit(x, label);
      assert.equal(m.params.numClass, 2);
      assert.deepEqual(m.predictProba(x).shape, [x.length, 2]);
      assert.deepEqual(XGBClassifier.load(m.save(), { numClass: m.params.numClass }).classes, [0, 1]);
      assert.deepEqual(m.predict(x, { threshold: 0.4 }), m.predictProba(x).toArray().map((r) => Number(r[1]! > 0.4)));
      const before = m.save();
      assert.throws(() => m.setParams({ objective: 'binary:logitraw' }), failure('ERR_INVALID_PARAMETER', /objective/));
      assert.deepEqual(m.save(), before);
    }
    const binary = new XGBClassifier({ nEstimators: 1 }).fit(x, label);
    const before = binary.save();
    assert.throws(() => binary.setParams({ numClass: 5 }), failure('ERR_INVALID_PARAMETER', /numClass/));
    assert.throws(() => XGBClassifier.load(before, { numClass: 5 }), failure('ERR_INVALID_PARAMETER', /numClass/));
    assert.deepEqual(binary.save(), before);
  });

  test('independent targets are never decoded as competing classes', () => {
    const data = new DMatrix(x, { label: label.map((v) => [v, 1 - v, v]) });
    const { booster } = train({ objective: 'binary:logistic' }, data, { numBoostRound: 2 });
    const wrong = failure('ERR_INVALID_MODEL', /one label per row.*Booster/);
    for (const file of [booster.save(), booster.save('json')]) {
      assert.deepEqual(Booster.load(file).predict(x).shape, [x.length, 3]);
      assert.throws(() => XGBClassifier.load(file), wrong);
      assert.throws(() => XGBClassifier.load(file, { classes: ['a', 'b', 'c'] }), wrong);
      assert.throws(() => new XGBClassifier().fit(x, label, { xgbModel: file }), wrong);
    }
    assert.throws(() => new XGBClassifier({ numTarget: 3 }), failure('ERR_INVALID_PARAMETER', /numTarget/));
  });

  test('can be trained again with other classes', () => {
    const m = new XGBClassifier<string>({ nEstimators: 5 }).fit(x, names);
    m.fit(x, label.map((v) => (v ? 'yes' : 'no')));
    assert.deepEqual(m.classes, ['no', 'yes']);
    assert.ok(m.score(x, label.map((v) => (v ? 'yes' : 'no'))) > 0.9);
    m.fit(x, names);
    assert.equal(m.predictProba(x).shape[1], 3);
  });

  test('saves its classes', () => {
    const m = new XGBClassifier<string>({ nEstimators: 5 }).fit(x, names);
    for (const file of [m.save(), m.save('json')]) {
      const loaded = XGBClassifier.load<string>(file);
      assert.deepEqual(loaded.classes, m.classes);
      assert.deepEqual(loaded.predict(x), m.predict(x));
      assert.equal(loaded.params.objective, 'multi:softprob');
    }
    assert.deepEqual([...m.booster.attributes], [['classes', '["high","low","mid"]']]);
    assert.deepEqual(XGBClassifier.load<string>(m.booster.save()).classes, m.classes);
    assert.throws(() => XGBRegressor.load(m.save()), failure('ERR_INVALID_MODEL', /belongs to a classifier, not to a regressor/));
    assert.deepEqual(XGBClassifier.load(train({ objective: 'binary:logistic' }, matrix('label')).booster.save()).classes, [0, 1]);
  });

  test('keeps the classes of the model it continues', () => {
    const params = { nEstimators: 5 };
    const first = new XGBClassifier<string>(params).fit(x, names);
    const rows = x.filter((_, i) => names[i] !== 'high');
    const some = names.filter((n) => n !== 'high');
    for (const xgbModel of [first, first.save(), first.booster, Booster.load(first.booster.save())]) {
      const more = new XGBClassifier<string>(params).fit(rows, some, { xgbModel });
      assert.deepEqual(more.classes, ['high', 'low', 'mid']);
      assert.equal(more.booster.numBoostedRounds, 10);
      assert.deepEqual(more.predictProba(x).shape, [200, 3]);
      assert.ok(more.score(rows, some) > 0.9);
      assert.deepEqual([...more.booster.attributes.keys()], ['classes']);
    }
    const one = new XGBClassifier<string>(params).fit([rows[0]!], [some[0]!], { xgbModel: first });
    assert.deepEqual(one.classes, first.classes);
    assert.throws(
      () => new XGBClassifier<string>(params).fit(x, names.map((n) => (n === 'mid' ? 'medium' : n)), { xgbModel: first }),
      failure('ERR_INVALID_DATA', /has the classes "high", "low", "mid", the label "medium" is none of them/),
    );
    const numbered = train({ objective: 'multi:softprob', numClass: 3 }, new DMatrix(x, { label: names.map((n) => n.length - 3) })).booster;
    assert.deepEqual(new XGBClassifier(params).fit(x, label, { xgbModel: numbered }).classes, [0, 1, 2]);
  });

  test('names the classes of models from elsewhere', () => {
    const { booster } = train({ objective: 'binary:logistic' }, matrix('label'));
    const m = XGBClassifier.load(booster.save(), { classes: ['lo', 'hi'] });
    const first: 'lo' | 'hi' = m.predict(x)[0]!;
    assert.equal(first, XGBClassifier.load(booster.save()).predict(x)[0] === 1 ? 'hi' : 'lo');
    assert.deepEqual(XGBClassifier.load(m.save()).classes, ['lo', 'hi']);
    assert.deepEqual(XGBClassifier.load(m.booster.save()).classes, ['lo', 'hi']);
    assert.deepEqual([...XGBClassifier.load(m.save(), { classes: [0, 1] }).booster.attributes], []);
    assert.throws(() => XGBClassifier.load(m.save(), { classes: ['a', 1] }), failure('ERR_INVALID_DATA', /received string and number/));
    assert.throws(() => XGBClassifier.load(booster.save(), { classes: ['a'] }), failure('ERR_INVALID_PARAMETER', /the 2 different classes/));
    assert.throws(() => XGBClassifier.load(train({}, matrix()).booster.save()), failure('ERR_INVALID_MODEL', /knows no classes/));
  });

  test('saves its classes in the middle of the training', () => {
    const files: Uint8Array[] = [];
    const callbacks = [checkpoint(2, (b) => void files.push(b.save()))];
    const m = new XGBClassifier<string>({ nEstimators: 5, callbacks }).fit(x, names);
    assert.deepEqual(files.map((f) => XGBClassifier.load(f).classes), [m.classes, m.classes]);
    assert.deepEqual([...m.booster.attributes.keys()], ['classes']);
  });

  test('works with objectives for classes', () => {
    const other = { objective: 'reg:squarederror' } as unknown as ClassifierParams;
    assert.throws(() => new XGBClassifier(other), failure('ERR_INVALID_PARAMETER', /`reg:squarederror` is no objective for classes/));
    assert.throws(() => new XGBClassifier().setParams(other), failure('ERR_INVALID_PARAMETER', /no objective for classes/));
  });

  test('refuses files with damaged class lists', () => {
    const { booster } = new XGBClassifier<string>({ nEstimators: 2 }).fit(x, names);
    for (const text of ['["a"', '["a","b"]', '3', '["a","a","b"]', '[1,2,"a"]', '[null,null,null]', '[1,2,3.5]', '[{}, {}, {}]']) {
      booster.attributes.set('classes', text);
      assert.throws(() => XGBClassifier.load(booster.save()), failure('ERR_INVALID_MODEL', /"classes"/));
      assert.throws(() => new XGBClassifier().fit(x, label, { xgbModel: booster }), failure('ERR_INVALID_MODEL', /"classes"/));
    }
  });

  test('class names stay valid through overrides and later predictions', () => {
    const m = new XGBClassifier({ nEstimators: 1 }).fit(x, label);
    for (const classes of [[1, 1.5], [0, NaN], [1, Infinity], [0, undefined as never]]) {
      assert.throws(() => XGBClassifier.load(m.save(), { classes }), failure('ERR_INVALID_DATA', /whole|labels/));
    }
    const names = ['z', 'a'];
    const renamed = XGBClassifier.load(m.save(), { classes: names });
    names.reverse();
    assert.throws(() => (renamed.classes as string[]).reverse(), TypeError);
    assert.deepEqual(renamed.classes, ['z', 'a']);
    assert.deepEqual(XGBClassifier.load(renamed.save()).classes, renamed.classes);
    assert.throws(() => m.score(x, label.map((v, i) => i === 1 ? undefined as never : v)), failure('ERR_INVALID_DATA', /label undefined/));
  });

  test('checks labels', () => {
    const m = new XGBClassifier<number>();
    assert.throws(() => m.fit(x, []), failure('ERR_INVALID_DATA', /empty/));
    assert.throws(() => m.fit(x, y), failure('ERR_INVALID_DATA', /are whole.*`XGBRegressor`/));
    assert.throws(() => m.fit(x, [1, 'a'] as number[]), failure('ERR_INVALID_DATA', /number and string/));
    assert.throws(() => m.fit(x, x as unknown as number[]), failure('ERR_INVALID_DATA', /one label per row/));
    assert.throws(() => m.fit(x, label.map(BigInt) as unknown as number[]), failure('ERR_INVALID_DATA', /numbers, strings or booleans, received bigint/));
    assert.throws(() => m.fit(x, label.map(() => 1)), failure('ERR_INVALID_DATA', /at least two classes, every label is 1/));
    const fitted = new XGBClassifier<number>({ nEstimators: 2 }).fit(x, label);
    assert.throws(() => fitted.score(x, label.map(String) as unknown as number[]), failure('ERR_INVALID_DATA', /type number, received the label "/));
    assert.throws(() => fitted.score(x, [1]), failure('ERR_INVALID_DATA', /each of the 200 rows, received 1/));
    assert.throws(() => m.fit(x, label, { evalSet: [{ x, y: label.map(() => 3) }] }), failure('ERR_INVALID_DATA', /class 3 is absent/));
  });
});

describe('XGBRanker', () => {
  const qid = x.map((_, i) => Math.floor(i / 10));
  const relevance = y.map((v) => (v > 1 ? 2 : v > 0 ? 1 : 0));

  test('a linear ranker scores its final weights after early stopping', () => {
    const m = new XGBRanker({
      booster: 'gblinear', nEstimators: 5, earlyStoppingRounds: 1, verbosity: 0,
      customMetrics: { flat: () => 1 }, maximize: true,
    }).fit(x, relevance, { qid, evalSet: [{ x, y: relevance, qid }] });
    assert.equal(m.bestIteration, 0);
    assert.equal(m.booster.numBoostedRounds, 2);
    assert.equal(m.score(x, relevance, { qid }), 1);
    const restored = XGBRanker.load(m.save());
    const scores = restored.booster.evaluate(new DMatrix(x, { label: relevance, qid }));
    assert.equal(restored.score(x, relevance, { qid }), Object.values(scores).at(-1));
  });

  test('learns the order within queries', () => {
    const m = new XGBRanker({ nEstimators: 20 }).fit(x, relevance, { qid });
    assert.ok(m.score(x, relevance, { qid }) > 0.95);
    const group = Array.from({ length: 20 }, () => 10);
    assert.equal(new XGBRanker({ nEstimators: 20 }).fit(x, relevance, { group }).save('json'), m.save('json'));
    assert.deepEqual([...XGBRanker.load(m.save()).predict(x)], [...m.predict(x)]);
    const named = new XGBRanker({ nEstimators: 20 }).fit(x.map(([a, b, c]) => ({ a, b, c })), relevance, { qid });
    assert.equal(named.score(x.map(([a, b, c]) => ({ c, b, id: 1, a })), relevance, { qid }), m.score(x, relevance, { qid }));
    assert.throws(() => named.score(x.map(([a, b]) => ({ a, b })), relevance, { qid }), failure('ERR_FEATURE_MISMATCH', /lacks the features "c"/));
  });

  test('needs queries and a ranking objective', () => {
    assert.throws(() => new XGBRanker().fit(x, relevance, {} as RankFitOptions), failure('ERR_INVALID_DATA', /Pass `qid` or `group`/));
    const other = { objective: 'reg:squarederror' } as unknown as RankerParams;
    assert.throws(() => new XGBRanker(other), failure('ERR_INVALID_PARAMETER', /rank:ndcg/));
    assert.throws(() => new XGBRanker().setParams(other), failure('ERR_INVALID_PARAMETER', /rank:ndcg/));
  });
});

describe('asynchronous training', () => {
  const qid = x.map((_, i) => Math.floor(i / 10));

  test('gives the same models', async () => {
    const params = { nEstimators: 12, earlyStoppingRounds: 3, maxDepth: 3 };
    const evalSet = [{ x: other.x, y: other.y }];
    const a = await new XGBRegressor(params).fitAsync(x, y, { evalSet });
    const b = new XGBRegressor(params).fit(x, y, { evalSet });
    assert.equal(a.save('json'), b.save('json'));
    assert.deepEqual(a.evalsResult, b.evalsResult);
    const names = label.map((v) => ['low', 'high'][v]!);
    const c = await new XGBClassifier<string>({ nEstimators: 5 }).fitAsync(x, names);
    assert.deepEqual([c.classes, c.predict(x)], [['high', 'low'], new XGBClassifier<string>({ nEstimators: 5 }).fit(x, names).predict(x)]);
    const r = await new XGBRanker({ nEstimators: 5 }).fitAsync(x, label, { qid });
    assert.equal(r.save('json'), new XGBRanker({ nEstimators: 5 }).fit(x, label, { qid }).save('json'));
  });

  test('keeps the former model until it is done or stopped', async () => {
    const m = new XGBClassifier<string>({ nEstimators: 2 }).fit([[1], [2], [3], [4]], ['a', 'a', 'b', 'b']);
    const former = m.booster;
    const stop = new AbortController();
    let seen: unknown;
    const afterRound = ({ round }: { round: number }): void => {
      if (round !== 5) return;
      seen = [m.booster === former, m.classes];
      stop.abort(new Error('enough'));
    };
    m.setParams({ nEstimators: 1000, callbacks: [{ afterRound }] });
    await assert.rejects(m.fitAsync(x, label.map(String), { signal: stop.signal }), /enough/);
    assert.deepEqual(seen, [true, ['a', 'b']]);
    assert.deepEqual([m.booster === former, m.classes], [true, ['a', 'b']]);
  });

  test('lets other work run', async () => {
    const large = problem(3000);
    let ticks = 0;
    const timer = setInterval(() => ++ticks, 1);
    await new XGBRegressor({ nEstimators: 300 }).fitAsync(large.x, large.y).finally(() => clearInterval(timer));
    assert.ok(ticks > 0);
  });

  test('reports mistakes through the promise', async () => {
    const m = new XGBRegressor();
    await assert.rejects(m.fitAsync(x, [1]), failure('ERR_INVALID_DATA', /`label` needs one entry/));
    await assert.rejects(m.fitAsync(x, y, null as never), failure('ERR_INVALID_PARAMETER', /options of `fitAsync` are an object/));
    const controller = new AbortController() as unknown as AbortSignal;
    await assert.rejects(m.fitAsync(x, y, { signal: controller }), failure('ERR_INVALID_PARAMETER', /`signal` is an `AbortSignal`/));
    await assert.rejects(m.fitAsync(x, y, { singal: 1 } as object), failure('ERR_INVALID_PARAMETER', /`fitAsync` has no option `singal`.*`signal`/));
    assert.throws(() => m.fit(x, y, { signal: AbortSignal.abort() } as object), failure('ERR_INVALID_PARAMETER', /`fit` has no option `signal`/));
    await assert.rejects(new XGBRanker().fitAsync(x, label, {} as RankFitOptions), failure('ERR_INVALID_DATA', /Pass `qid` or `group`/));
    await assert.rejects(m.fitAsync(x, y, { signal: AbortSignal.abort() }), { name: 'AbortError' });
  });
});

test('estimators share parameters', () => {
  const shared = { nEstimators: 2, maxDepth: 2 } satisfies EstimatorParams;
  const python = fromPythonParams({ n_estimators: 2, max_depth: 2 });
  for (const params of [shared, python]) {
    const models = [new XGBRegressor(params), new XGBClassifier(params), new XGBRanker(params)];
    for (const m of models) assert.deepEqual([m.params.nEstimators, m.params.maxDepth], [2, 2]);
  }
  assert.equal(new XGBClassifier(fromPythonParams({ objective: 'binary:hinge' })).params.objective, 'binary:hinge');
  // @ts-expect-error The objective belongs to regression.
  assert.throws(() => new XGBClassifier(fromPythonParams({ objective: 'reg:squarederror' })), failure('ERR_INVALID_PARAMETER', /no objective for classes/));
});

test('parameters can change after training', () => {
  const m = new XGBRegressor({ nEstimators: 3 }).fit(x, y).setParams({ maxDepth: 2, nEstimators: 4 });
  assert.deepEqual([m.params.maxDepth, m.params.nEstimators], [2, 4]);
  assert.equal(m.fit(x, y).booster.numBoostedRounds, 4);
  m.setParams({ eta: 0.5 }).setParams({ learningRate: 0.1 }).setParams({ eta: 0.05 });
  assert.deepEqual([m.params.eta, 'learningRate' in m.params], [0.05, false]);
  assert.equal(m.fit(x, y).save('json'), new XGBRegressor({ nEstimators: 4, maxDepth: 2, learningRate: 0.05 }).fit(x, y).save('json'));
  assert.ok(m.booster instanceof Booster);
});
