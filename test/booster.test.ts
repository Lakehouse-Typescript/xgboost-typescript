import assert from 'node:assert/strict';
import { afterEach, beforeEach, describe, test } from 'node:test';
import {
  Booster,
  DMatrix,
  fromPythonParams,
  Prediction,
  setWarningHandler,
  train,
  XGBOOST_VERSION,
  XGBoostError,
  XGBRegressor,
  type CustomObjective,
  type MatrixInput,
  type ModelJson,
  type XGBoostErrorCode,
  type Params,
  type WarningHandler,
} from '../src/index.ts';
import { RowReader } from '../src/booster/rows.ts';
import { Dataset } from '../src/data/dataset.ts';
import { parseUbjson, writeUbjson } from '../src/io/json.ts';
import { failure, matrix, numbers, problem } from './support/data.ts';

const { x, y, label } = problem();
const classes = y.map((v) => (v < -1 ? 0 : v < 1 ? 1 : 2));
const multi = train({ objective: 'multi:softprob', numClass: 3 }, new DMatrix(x, { label: classes }), { numBoostRound: 4 }).booster;
const plain = train({ maxDepth: 3 }, matrix(), { numBoostRound: 6 }).booster;

let warnings: string[] = [];
let previous: WarningHandler | null = null;
beforeEach(() => {
  warnings = [];
  previous = setWarningHandler((m) => void warnings.push(m));
});
afterEach(() => void setWarningHandler(previous));

describe('parameters', () => {
  test('are checked by name and value', () => {
    const cases: [Params, RegExp][] = [
      [{ maxDept: 3 } as Params, /maxDepth/],
      [{ max_depth: 3 } as Params, /maxDepth/],
      [{ maxDepth: -1 }, /max_?[dD]epth/],
      [{ subsample: 2 }, /subsample/],
      [{ objective: 'reg:linearish' as 'reg:logistic' }, /reg:linearish/],
      [{ treeMethod: 'gpu_hist' as 'hist' }, /gpu_hist/],
      [{ evalMetric: 'accuracy' as 'auc' }, /accuracy/],
      [{ evalMetric: 'ndcg@x' as 'ndcg' }, /takes a number of rows, for example "ndcg@10"/],
      [{ learningRate: 0.1, eta: 0.1 }, /`eta` is another name of `learningRate`/],
      [{ objective: 'reg:quantileerror', quantileAlpha: 2 }, /`quantileAlpha`/],
      [null as unknown as Params, /Parameters are an object.*received null/],
      [[] as Params, /Parameters are an object.*received an array/],
      [new Map([['maxDepth', 3]]) as Params, /Parameters are an object.*received a Map/],
    ];
    for (const [params, message] of cases) {
      assert.throws(() => train(params, matrix(), { numBoostRound: 1, evals: { d: matrix() } }), failure('ERR_INVALID_PARAMETER', message));
    }
  });

  test('are read like XGBoost reads them, down to the last bit', () => {
    // Value in Python and what `save_config` printed for it.
    const single: [number | string, string][] = [
      [1.18, '1.18000007'],
      [4.53, '4.52999973'],
      [7.72, '7.72000027'],
      [0.1, '0.100000001'],
      [1000, '1000'],
      [1.3e-7, '1.29999989e-07'],
      [0.00061, '0.000609999988'],
      [7.8e16, '7.80000077e+16'],
      [5890000000000, '5.88999977e+12'],
      ['1.18', '1.18000007'],
      ['+7.8E+16', '7.80000077e+16'],
      ['inf', 'inf'],
    ];
    const read = (params: object): any => JSON.parse(new Booster(params).saveConfig()).learner;
    for (const [value, text] of single) {
      assert.equal(read({ regLambda: value }).gradient_booster.tree_train_param.lambda, text, `regLambda: ${value}`);
    }
    const double: [number, string][] = [
      [1.86, '1.8599999999999999'],
      [2.22e-7, '2.2200000000000003e-07'],
      [5.52e19, '5.5199999999999992e+19'],
    ];
    for (const [value, text] of double) {
      const { lambdarank_param: param } = read({ objective: 'rank:ndcg', lambdarankBiasNorm: value }).objective;
      assert.equal(param.lambdarank_bias_norm, text, `lambdarankBiasNorm: ${value}`);
    }
    for (const value of ['', '.', '1.2.3', '0x10', '1e', 'one', NaN, {}, [1]]) {
      assert.throws(() => new Booster({ regLambda: value as number }), failure('ERR_INVALID_PARAMETER', /`regLambda` expects a number/));
    }
  });

  test('without effect are reported once', () => {
    new Booster({ maxDepth: 3, huberSlope: 2 });
    assert.equal(warnings.length, 1);
    assert.match(warnings[0]!, /`huberSlope`/);
    new Booster({ huberSlope: 2, verbosity: 0 });
    new Booster({ huberSlope: 2, validateParameters: false });
    assert.equal(warnings.length, 1);
  });

  test('of Python are translated', () => {
    assert.deepEqual(fromPythonParams({ max_depth: 4, eta: 0.1, colsample_bytree: 0.5 }), { maxDepth: 4, eta: 0.1, colsampleBytree: 0.5 });
    const estimator = new XGBRegressor(fromPythonParams({ n_estimators: 7, early_stopping_rounds: 3 }));
    assert.deepEqual([estimator.params.nEstimators, estimator.params.earlyStoppingRounds], [7, 3]);
    assert.throws(() => new Booster(fromPythonParams({ max_dept: 4 } as object)), failure('ERR_INVALID_PARAMETER', /maxDept/));
  });

  test('are explained by their cause', () => {
    const labels = (label: number[]) => new DMatrix([[1], [2]], { label });
    const cases: [Params, number[], RegExp, XGBoostErrorCode][] = [
      [{ objective: 'binary:logistic' }, [1, 2], /Labels must be in \[0, 1\]/, 'ERR_INVALID_DATA'],
      [{ objective: 'multi:softprob' }, [0, 1], /Set `numClass`/, 'ERR_INVALID_PARAMETER'],
      [{ boostFromAverage: false }, [0, 1], /needs a `baseScore`/, 'ERR_INVALID_PARAMETER'],
      [{ maxBin: 1 }, [0, 1], /`maxBin`/, 'ERR_INVALID_PARAMETER'],
      [{ objective: 'reg:squarederror', numClass: 3 }, [0, 1], /`numClass` belongs to the `multi:\*` objectives/, 'ERR_INVALID_PARAMETER'],
    ];
    for (const [params, label, message, code] of cases) {
      assert.throws(() => train(params, labels(label), { numBoostRound: 1 }), failure(code, message));
    }
  });

  test('changing the intercept refreshes the predictions', () => {
    const data = matrix();
    const b = new Booster({ maxDepth: 3 });
    for (let i = 0; i < 3; ++i) b.update(data);
    b.predict(data);
    b.setParams({ baseScore: 10 });
    assert.deepEqual([...b.predict(data)], [...Booster.load(b.save()).predict(data)]);
  });

  test('constraints take feature names', () => {
    const data = new DMatrix({ columns: { a: x.map((r) => r[0]!), b: x.map((r) => r[1]!), c: x.map((r) => r[2]!) } }, { label: y });
    const text = (p: Params) => train(p, data, { numBoostRound: 3 }).booster.save('json');
    assert.equal(text({ monotoneConstraints: { a: 1, c: -1 } }), text({ monotoneConstraints: [1, 0, -1] }));
    assert.equal(text({ interactionConstraints: [['a', 'b'], ['c']] }), text({ interactionConstraints: [[0, 1], [2]] }));
    assert.equal(text({ interactionConstraints: [Int32Array.of(0, 1), [2]] as never }), text({ interactionConstraints: [[0, 1], [2]] }));
    assert.equal(text({ interactionConstraints: [] }), text({}));
    assert.throws(() => text({ interactionConstraints: new Array(1) }), failure('ERR_INVALID_PARAMETER', /list of groups/));
    assert.throws(() => text({ interactionConstraints: [['a', 'z']] }), failure('ERR_INVALID_PARAMETER', /"z"/));
    assert.equal(
      text({ monotoneConstraints: { c: -1 }, interactionConstraints: [['c', 0], ['b']] }),
      text({ monotoneConstraints: [0, 0, -1], interactionConstraints: [[2, 0], [1]] }),
    );
    assert.throws(() => text({ monotoneConstraints: { z: 1 } }), failure('ERR_INVALID_PARAMETER', /"z"/));
    assert.throws(
      () => train({ monotoneConstraints: { a: 1 } }, matrix(), { numBoostRound: 1 }),
      failure('ERR_INVALID_PARAMETER', /need data with feature names/),
    );
  });

  test('constraints by name wait for the names of the data', () => {
    const named = new DMatrix({ columns: { a: x.map((r) => r[0]!), b: x.map((r) => r[1]!) } }, { label: y });
    const of = (b: Booster) => /"monotone_constraints":"([^"]*)"/.exec(b.saveConfig())![1];
    const unnamed = new DMatrix(x.map((r) => r.slice(0, 2)), { label: y });
    const start = () => new Booster({ monotoneConstraints: { a: -1 } });
    assert.equal(of(start().setParams({ interactionConstraints: [['a', 'b']] }).update(named)), '(-1,0)');
    assert.equal(of(start().setParams({ monotoneConstraints: [1, 0] }).update(named)), '(1,0)');
    assert.equal(of(start().setParams({ maxDepth: 2 }).copy().update(named)), '(-1,0)');
    assert.equal(of(new Booster().update(unnamed).setParams({ monotoneConstraints: { a: -1 } }).slice(0, 1).update(named)), '(-1,0)');
  });

  test('that are rejected change nothing', () => {
    const data = matrix('label');
    const good: Params = { objective: 'rank:pairwise', lambdarankUnbiased: true, evalMetric: ['auc'], maxDepth: 3 };
    const b = new Booster(good).update(data).update(data);
    const before = [b.saveConfig(), b.save('json')];
    const bad: object[] = [
      { eta: 0.1, seed: 9, maxDepth: -3 },
      { objective: 'nope' },
      { objective: 'binary:logistic', evalMetric: ['rmse', 'nope'] },
      { booster: 'gblinear', updater: 'nope' },
      { processType: 'update', updater: 'refresh', numClass: 3, baseScore: [1, 2] },
      { device: 'tpu', maxDepth: 5 },
    ];
    for (const p of bad) {
      assert.throws(() => b.setParams(p), { name: 'XGBoostError' });
      assert.deepEqual([b.saveConfig(), b.save('json')], before);
    }
    assert.throws(() => b.loadConfig(before[0]!.replace('"max_bin":"256"', '"max_bin":"x"')), { name: 'XGBoostError' });
    assert.deepEqual([b.saveConfig(), b.save('json')], before);
    const twin = new Booster(good).update(data).update(data);
    assert.equal(b.update(data).save('json'), twin.update(data).save('json'));
  });

  test('monotone constraints hold', () => {
    const { booster } = train({ monotoneConstraints: [0, -1, 0] }, matrix(), { numBoostRound: 10 });
    const p = booster.predict(Array.from({ length: 41 }, (_, i) => [0, i / 10 - 2, 0.5]));
    for (let i = 1; i < p.length; ++i) assert.ok(p[i]! <= p[i - 1]!);
  });
});

describe('predictions', () => {
  test('have shapes and row access', () => {
    const p = multi.predict(x);
    assert.ok(p instanceof Prediction && p instanceof Float32Array);
    assert.deepEqual(p.shape, [200, 3]);
    assert.equal(p.length, 600);
    assert.equal(p.row(7)[1], p[22]);
    assert.equal(p.get(7, 1), p[22]);
    assert.equal(p.get(200, 0), undefined);
    assert.equal(p.rows().length, 200);
    assert.deepEqual(p.toArray()[7], [...p.row(7)]);
    const rows: number[][] = p.toArray(2);
    assert.equal(rows[7]![1], p[22]);
    const flat: number[] = plain.predict(x).toArray(1);
    assert.equal(flat.length, 200);
    assert.throws(() => p.toArray(1), failure('ERR_INVALID_DATA', /shape \[200, 3\] with 2 dimensions, not 1/));
    for (const row of p.rows()) assert.ok(Math.abs(row.reduce((a, v) => a + v, 0) - 1) < 1e-6);
    const mapped = p.map((v) => v * 2);
    assert.ok(!(mapped instanceof Prediction) && mapped instanceof Float32Array);
  });

  test('strict shapes keep all dimensions', () => {
    assert.deepEqual(plain.predict(x).shape, [200]);
    assert.deepEqual(plain.predict(x, { strictShape: true }).shape, [200, 1]);
    assert.deepEqual(plain.predictLeaf(x).shape, [200, 6]);
    assert.deepEqual(plain.predictLeaf(x, { strictShape: true }).shape, [200, 6, 1, 1]);
    assert.deepEqual(multi.predictLeaf(x).shape, [200, 12]);
    assert.deepEqual(plain.predictContributions(x).shape, [200, 4]);
    assert.deepEqual(multi.predictContributions(x).shape, [200, 3, 4]);
    assert.deepEqual(plain.predictInteractions(x).shape, [200, 4, 4]);
    assert.deepEqual(multi.predictInteractions(x).shape, [200, 3, 4, 4]);
  });

  test('contributions add up to the margin', () => {
    const margin = multi.predict(x, { outputMargin: true });
    for (const approximate of [false, true]) {
      const parts = multi.predictContributions(x, { approximate });
      for (let r = 0; r < 200; ++r) {
        for (let k = 0; k < 3; ++k) {
          const sum = [0, 1, 2, 3].reduce((s, f) => s + parts.get(r, k, f)!, 0);
          assert.ok(Math.abs(sum - margin.get(r, k)!) < 1e-4);
        }
      }
    }
    const pairs = plain.predictInteractions(x);
    const single = plain.predictContributions(x);
    for (let f = 0; f < 4; ++f) {
      const sum = [0, 1, 2, 3].reduce((s, g) => s + pairs.get(3, f, g)!, 0);
      assert.ok(Math.abs(sum - single.get(3, f)!) < 1e-4);
      assert.ok(Math.abs(pairs.get(3, f, 0)! - pairs.get(3, 0, f)!) < 1e-6);
    }
  });

  test('few rows and many rows agree', () => {
    const { booster } = train({ maxDepth: 11, minChildWeight: 0 }, matrix('y', 3000), { numBoostRound: 5 });
    const rows = problem(100, 9).x;
    rows[3]![1] = NaN;
    const all = booster.predict(rows);
    rows.forEach((r, i) => assert.equal(booster.predict([r])[0], all[i]));
  });

  test('one margin rounds each weighted tree like a batch with the same range and base margin', () => {
    const { booster } = train({ booster: 'dart', rateDrop: 0.5, seed: 7 }, matrix(), { numBoostRound: 14 });
    const rows = x.map((row, i) => (i % 3 ? row : [NaN, row[1]!, NaN]));
    const baseMargin = rows.map((_, i) => i / 7 - 1);
    const options = { iterationRange: [2, 13] as const, outputMargin: true };
    const all = booster.predict(rows, { ...options, baseMargin });
    rows.forEach((row, i) => {
      assert.equal(booster.predict([row], { ...options, baseMargin: [baseMargin[i]!] })[0], all[i]);
    });
  });

  test('repeated splits on one feature explain the whole difference from the mean', () => {
    const rows = Array.from({ length: 256 }, (_, i) => [i % 32]);
    const label = rows.map(([v]) => Math.sin(v! / 3));
    const { booster } = train({ maxDepth: 6 }, new DMatrix(rows, { label }), { numBoostRound: 1 });
    const input = [[NaN], [0], [31], [12], [NaN], [17]];
    const values = booster.predict(input);
    const parts = booster.predictContributions(input);
    const pairs = booster.predictInteractions(input);
    values.forEach((value, i) => {
      assert.ok(Math.abs(value - parts[2 * i + 1]! - parts[2 * i]!) < 1e-5);
      assert.equal(pairs[4 * i], parts[2 * i]);
    });
  });

  test('a typed row respects its offset and missing marker without changing the input', () => {
    const data = Float32Array.of(Infinity, 0, 0.5, -1, Infinity);
    const row = data.subarray(1, 4);
    const owned = new DMatrix([row]);
    assert.deepEqual(plain.predict([row], { missing: 0 }), plain.predict([[NaN, 0.5, -1]]));
    assert.equal(row[0], 0);
    const first = plain.predict([row]);
    row.fill(7);
    assert.deepEqual(plain.predict(owned), first);
    assert.deepEqual(plain.predict([row]), plain.predict([[7, 7, 7]]));
  });

  test('leave the data of the caller alone', () => {
    const rows = 100;
    const data = Float32Array.from({ length: rows * 3 }, (_, i) => (i * 37) % 11);
    const label = Float32Array.from({ length: rows }, (_, i) => data[3 * i]!);
    const b = train({}, new DMatrix({ data, shape: [rows, 3] }, { label }), { numBoostRound: 3 }).booster;
    const before = data.slice();
    const input = { data, shape: [rows, 3] } as const;
    const zeroIsMissing = b.predict(input, { missing: 0 });
    b.predictContributions(input);
    assert.deepEqual(data, before);
    assert.deepEqual([...zeroIsMissing], [...b.predict({ data: data.map((v) => v || NaN), shape: [rows, 3] })]);
    // Later changes show in the next prediction, also in a matrix with its own copy.
    const matrix = new DMatrix(input);
    const first = b.predict(input);
    data.fill(10);
    assert.deepEqual([...b.predict(matrix)], [...first]);
    assert.notDeepEqual([...b.predict(input)], [...first]);
  });

  test('iteration ranges select rounds', () => {
    const range = plain.predict(x, { iterationRange: [0, 2] });
    assert.deepEqual([...range], [...plain.slice(0, 2).predict(x)]);
    assert.throws(() => plain.predict(x, { iterationRange: [0, 99] }), failure('ERR_INVALID_PARAMETER', /round/i));
  });

  test('base margins replace the intercept', () => {
    const base = plain.predict(x, { baseMargin: new Float32Array(200) });
    const usual = plain.predict(x);
    assert.ok(Math.abs(usual[0]! - base[0]! - plain.intercept[0]!) < 1e-5);
  });

  test('named data is matched by name', () => {
    const columns = { a: x.map((r) => r[0]!), b: x.map((r) => r[1]!) };
    const { booster } = train({}, new DMatrix({ columns }, { label: y }), { numBoostRound: 3 });
    const expected = booster.predict({ columns })[5];
    assert.equal(booster.predict([{ extra: 'x', b: columns.b[5]!, a: columns.a[5]! }])[0], expected);
    assert.equal(booster.predict([[columns.a[5]!, columns.b[5]!]])[0], expected);
    assert.throws(() => booster.predict([{ a: 1 }]), failure('ERR_FEATURE_MISMATCH', /lacks the features "b"/));
    assert.throws(() => booster.predict([{ a: 1, b: 2 }, { a: 1 }]), failure('ERR_FEATURE_MISMATCH', /Row 1 lacks the feature "b"/));
    assert.throws(() => booster.predict([[1, 2, 3]]), failure('ERR_FEATURE_MISMATCH', /expects 2 features, the data has 3/));
    assert.throws(() => booster.predict(new DMatrix({ columns: { b: [1], a: [2] } })), failure('ERR_FEATURE_MISMATCH', /expects the order/));
    assert.throws(
      () => booster.predict(new DMatrix({ columns: { b: [1], c: [2] } })),
      failure('ERR_FEATURE_MISMATCH', /data lacks .*a.*model does not know .*c/),
    );
    assert.throws(() => booster.predict(new DMatrix([[1, 2]])), failure('ERR_FEATURE_MISMATCH', /no names/));
  });

  test('need all columns of the model', () => {
    const narrow = new DMatrix([[1, 2]], { label: [1] });
    const runs = [
      () => plain.predict(narrow),
      () => plain.predict([[1, 2]]),
      () => plain.predictContributions(narrow),
      () => plain.evaluate(narrow),
      () => train({}, matrix(), { evals: { narrow } }),
    ];
    for (const run of runs) assert.throws(run, failure('ERR_FEATURE_MISMATCH', /expects 3 features, the data has 2/));
  });

  test('named data needs names in the model', () => {
    const named = { columns: { b: [1, 2], a: [3, 4], c: [5, 6] } };
    assert.throws(() => plain.predict(named), failure('ERR_FEATURE_MISMATCH', /trained without feature names.*`featureNames`/));
    const numbered = [{ f2: 5, f0: 3, f1: 1 }];
    assert.deepEqual([...plain.predict(numbered)], [...plain.predict([[3, 1, 5]])]);
    const copy = plain.copy();
    copy.featureNames = ['a', 'b', 'c'];
    assert.deepEqual([...copy.predict(named)], [...plain.predict([[3, 1, 5], [4, 2, 6]])]);
  });

  test('categories and numbers stay apart', () => {
    const rows = [[0, 1], [1, 2], [2, 1], [0, 5]];
    const featureNames = ['kind', 'size'];
    const typed = new DMatrix(rows, { label: [1, 2, 3, 4], featureNames, featureTypes: ['c', 'q'] });
    const model = train({ minChildWeight: 0 }, typed).booster;
    const wrong = new DMatrix(rows, { featureNames, featureTypes: ['q', 'q'] });
    assert.throws(() => model.predict(wrong), failure('ERR_FEATURE_MISMATCH', /"kind" holds categories in the model and numbers in the data/));
    assert.deepEqual([...model.predict(new DMatrix(rows, { featureNames }))], [...model.predict(typed)]);
    assert.equal(model.predict(new DMatrix(rows, { featureNames, featureTypes: ['c', 'int'] })).length, 4);
  });

  test('that are too large for one array are refused', () => {
    const wide = new DMatrix({ format: 'csr', indptr: [0, 1, 2], indices: [0, 99_999], data: [1, 2], shape: [2, 100_000] }, { label: [0, 1] });
    const { booster } = train({ minChildWeight: 0 }, wide, { numBoostRound: 1 });
    assert.throws(() => booster.predictInteractions(wide), failure('ERR_UNSUPPORTED', /no room for .* rows/));
  });

  test('become nested arrays in JSON', () => {
    assert.equal(JSON.stringify(new Prediction(Float32Array.of(1, 2, 3, 4), [2, 2])), '[[1,2],[3,4]]');
    assert.equal(JSON.stringify({ p: new Prediction(Float32Array.of(0.5), [1]) }), '{"p":[0.5]}');
  });

  test('text categories are translated by the model', () => {
    const city = x.map((_, i) => ['Hue', 'Hanoi', 'Saigon'][i % 3]!);
    const target = x.map((_, i) => [1, 5, 9][i % 3]!);
    const { booster } = train({ minChildWeight: 0 }, new DMatrix({ columns: { city } }, { label: target }), { numBoostRound: 30 });
    const [saigon, hue] = booster.predict([{ city: 'Saigon' }, { city: 'Hue' }]);
    assert.ok(Math.abs(saigon! - 9) < 0.01 && Math.abs(hue! - 1) < 0.01);
    assert.deepEqual([...booster.predict({ columns: { city: ['Saigon'] } })], [saigon]);
    assert.deepEqual([...booster.predict(new DMatrix({ columns: { city: ['Saigon'] } }))], [saigon]);
    const copy = Booster.load(booster.save());
    assert.equal(copy.predict([{ city: 'Saigon' }])[0], saigon);
    assert.throws(() => booster.predict([{ city: 'Paris' }]), failure('ERR_FEATURE_MISMATCH', /Paris.*`unknownCategories: 'missing'`/));
  });

  test('new categories can count as missing values', () => {
    const city = x.map((_, i) => ['Hue', 'Hanoi', null][i % 3]!);
    const label = x.map((_, i) => [1, 5, 9][i % 3]!);
    const { booster } = train({ minChildWeight: 0 }, new DMatrix({ columns: { city } }, { label }), { numBoostRound: 30 });
    assert.deepEqual(booster.categories, [['Hanoi', 'Hue']]);
    assert.deepEqual(Booster.load(booster.save()).categories, booster.categories);
    assert.equal(plain.categories, null);
    const [hue, hanoi, none] = booster.predict([{ city: 'Hue' }, { city: 'Hanoi' }, { city: null }]);
    const rows = [{ city: 'Paris' }, { city: 'Hanoi' }, { city: null }, { city: 'Hue' }];
    const unknownCategories = 'missing';
    assert.deepEqual([...booster.predict(rows, { unknownCategories })], [none, hanoi, none, hue]);
    assert.deepEqual([...booster.predict(new DMatrix(rows, { unknownCategories }))], [none, hanoi, none, hue]);
    const more = new DMatrix(rows, { unknownCategories, label: [9, 5, 9, 1] });
    assert.ok(booster.evaluate(more).rmse! < 0.01);
    assert.deepEqual(train({}, more, { xgbModel: booster, numBoostRound: 1 }).booster.categories, booster.categories);
    assert.throws(() => booster.predict(rows, { unknownCategories: 'ignore' as 'error' }), failure('ERR_INVALID_PARAMETER', /"ignore"/));
  });

  test('whole numbers as categories need named data', () => {
    const zip = [900, 100, 500, 100];
    const d = new DMatrix({ columns: { zip } }, { featureTypes: { zip: 'c' }, label: [1, 2, 3, 2] });
    const b = train({ minChildWeight: 0 }, d, { numBoostRound: 3 }).booster;
    assert.deepEqual([...b.predict({ columns: { zip } })], [...b.predict(d)]);
    assert.deepEqual([...b.predict(zip.map((v) => ({ zip: v })))], [...b.predict(d)]);
    assert.throws(() => b.predict([[900]]), failure('ERR_INVALID_DATA', /"zip" has whole numbers as categories \(100, 500, 900/));
  });

  test('options are checked', () => {
    assert.throws(() => plain.predict(x, { iterationRange: [0, 1.5] }), failure('ERR_INVALID_PARAMETER', /whole numbers, received \[0, 1.5\]/));
    assert.throws(() => plain.predict(x, { iterationRange: 'bst' as 'best' }), failure('ERR_INVALID_PARAMETER', /is "best".*received "bst"/));
    assert.throws(() => plain.predict(x, { margin: true } as object), failure('ERR_INVALID_PARAMETER', /no option `margin`/));
    assert.throws(() => plain.predict(x, null as unknown as object), failure('ERR_INVALID_PARAMETER', /options of `predict` are an object/));
    const depth = { approximate: true } as object;
    assert.throws(() => plain.predict(x, depth), failure('ERR_INVALID_PARAMETER', /`predict` has no option `approximate`/));
    assert.throws(() => plain.predictLeaf(x, depth), failure('ERR_INVALID_PARAMETER', /`predictLeaf` has no option/));
    assert.throws(() => plain.predictInteractions(x, depth), failure('ERR_INVALID_PARAMETER', /`predictInteractions` has no option/));
    assert.throws(() => plain.slice(null as unknown as number), failure('ERR_INVALID_PARAMETER', /`slice` takes whole numbers/));
    for (const late of [{ baseMargin: x.map(() => 1) }, { missing: 0 }, { unknownCategories: 'missing' }] as const) {
      const [name] = Object.keys(late);
      assert.throws(() => plain.predict(matrix(), late), failure('ERR_INVALID_PARAMETER', new RegExp(`\`${name}\` tells how to read rows, a \`DMatrix\` has read them`)));
      assert.throws(() => plain.predictContributions(matrix(), late), failure('ERR_INVALID_PARAMETER', /has read them/));
    }
    assert.equal(plain.predict(matrix(), { missing: undefined }).length, 200);
  });

  test('refuse what is no data', () => {
    for (const wrong of [undefined, null, 'abc', 3] as unknown as number[][][]) {
      assert.throws(() => plain.predict(wrong), failure('ERR_INVALID_DATA', /Pass rows of numbers, records/));
    }
    assert.throws(() => plain.predict(x).row(200), failure('ERR_INVALID_DATA', /Row 200 lies outside of the 200 rows/));
  });

  test('empty data gives empty predictions', () => {
    assert.deepEqual(plain.predict([]).shape, [0]);
    assert.deepEqual(plain.predict({ data: [], shape: [0, 3] }).shape, [0]);
    assert.deepEqual(multi.predict({ data: [], shape: [0, 3] }).shape, [0, 3]);
  });
});

describe('model files', () => {
  test('go to a page or a server as they are', async () => {
    const parts: BlobPart[] = [plain.save(), plain.serialize()];
    assert.equal(new Blob(parts).size, plain.save().length + plain.serialize().length);
    assert.equal((await new Response(plain.save()).arrayBuffer()).byteLength, plain.save().length);
  });

  test('survive a round trip in every form', () => {
    const json = multi.save('json');
    const ubj = multi.save();
    const forms = [json, JSON.parse(json) as ModelJson, ubj, ubj.slice().buffer, Buffer.from(ubj), new TextEncoder().encode(json)];
    for (const form of forms) assert.equal(Booster.load(form).save('json'), json);
    assert.deepEqual(Booster.load(json).save(), ubj);
    assert.equal((JSON.parse(json) as { version: number[] }).version.join('.'), XGBOOST_VERSION);
  });

  test('may start with white space or a byte order mark', () => {
    const text = plain.save('json');
    for (const t of [` \n${text}`, `\ufeff${text}`]) {
      assert.equal(Booster.load(t).save('json'), text);
      assert.equal(Booster.load(new TextEncoder().encode(t)).save('json'), text);
    }
    assert.throws(() => Booster.load('model.ubj'), failure('ERR_INVALID_MODEL', /Pass the contents of a model file/));
  });

  test('are the same for every form of NaN', () => {
    const forms = Float32Array.of(1, 0, 0.5, 0);
    const files = [[0x7fc00000, 0xffc00000], [0xffc00000, 0x7fc00001]].map((bits) => {
      const all = new Uint32Array(forms.buffer.slice(0));
      [all[1], all[3]] = bits as [number, number];
      return writeUbjson({ list: new Float32Array(all.buffer), one: new Float32Array(all.buffer)[1]! });
    });
    assert.deepEqual(files[0], files[1]);
    const { list, one } = parseUbjson(files[0]!) as { list: Float32Array; one: number };
    assert.deepEqual([...list, one], [1, NaN, 0.5, NaN, NaN]);
  });

  test('are read after the promise', () => {
    const file = Promise.resolve(plain.save()) as unknown as Uint8Array;
    assert.throws(() => Booster.load(file), failure('ERR_INVALID_MODEL', /promise.*`await`/));
    assert.throws(() => plain.copy().loadConfig(null as unknown as string), failure('ERR_INVALID_PARAMETER', /`saveConfig`/));
  });

  test('stored category names keep leading U+FEFF and produce the same predictions', () => {
    const place = ['a', '\uFEFFa', 'z', 'd'];
    const data = { columns: { place } };
    const { booster } = train(
      { maxDepth: 3, minChildWeight: 0, regLambda: 0, learningRate: 1 },
      new DMatrix(data, { label: [0, 8, 4, 2] }), { numBoostRound: 4 },
    );
    const predictions = booster.predict(data);
    assert.notEqual(predictions[0], predictions[1]);
    for (const file of [booster.save(), booster.save('json'), booster.serialize()]) {
      const loaded = Booster.load(file);
      assert.equal(loaded.predict([{ place: 'a' }])[0], predictions[0]);
      assert.deepEqual(loaded.categories, booster.categories);
      assert.deepEqual(loaded.predict(data), predictions);
    }
  });

  test('UBJSON preserves U+FEFF inside feature names and attributes', () => {
    const data = { columns: { '\uFEFFplace': [0, 1] } };
    const { booster } = train({}, new DMatrix(data, { label: [1, 2] }), { numBoostRound: 1 });
    booster.attributes.set('tag', 'original');
    booster.attributes.set('\uFEFFtag', '\uFEFForiginal');
    const jsonBytes = new TextEncoder().encode('\uFEFF' + booster.save('json'));
    for (const file of [booster.save(), jsonBytes]) {
      const loaded = Booster.load(file);
      assert.deepEqual(loaded.featureNames, booster.featureNames);
      assert.deepEqual(Object.fromEntries(loaded.attributes), Object.fromEntries(booster.attributes));
      assert.deepEqual(loaded.predict(data), booster.predict(data));
    }
  });

  test('model categories reject lossy integers in text and typed arrays', () => {
    const data = new DMatrix({ columns: { city: ['a', 'b'] } }, { label: [1, 2] });
    const { booster } = train({}, data, { numBoostRound: 1 });
    const model = JSON.parse(booster.save('json'));
    const categories = model.learner.gradient_booster.model.cats.enc;
    for (const [type, values] of [
      [15, [0n, 9007199254740993n]], [15, [-9007199254740993n, 0n]], [16, [0n, -1n]],
    ] as const) {
      categories[0] = { type, values: values.map(Number) };
      assert.throws(() => Booster.load(JSON.stringify(model)), failure('ERR_INVALID_MODEL', /safe integer/));
      categories[0] = { type, values: BigInt64Array.from(values) };
      assert.throws(() => Booster.load(writeUbjson(model)), failure('ERR_INVALID_MODEL', /safe integer/));
    }
    const values = [Number.MIN_SAFE_INTEGER, Number.MAX_SAFE_INTEGER];
    categories[0] = { type: 15, values };
    const restored = Booster.load(model);
    assert.deepEqual(Booster.load(restored.save()).categories, [values]);
  });

  test('unreadable text and ambiguous category boundaries raise model errors', () => {
    const data = new DMatrix({ columns: { city: ['a', 'b'] } }, { label: [1, 2] });
    const { booster } = train({}, data, { numBoostRound: 1 });
    const model = JSON.parse(booster.save('json'));
    const categories = model.learner.gradient_booster.model.cats.enc;
    for (const [offsets, bytes] of [
      [[0, 1, 2], [0xc3, 0xa9]], [[0, 2, 1], [97, 98]], [[0, 1, 3], [97, 98]],
      [[1, 1, 2], [97, 98]], [[0, 1, 2], [97, 97]], [[0, 1, 2], [97, 354]],
    ]) {
      categories[0] = { offsets, utf8_bytes: bytes };
      assert.throws(() => Booster.load(model), failure('ERR_INVALID_MODEL', /categor|UTF-8/));
    }
  });

  test('with a missing list of categories are rejected', () => {
    const rows = x.map((_, i) => ({ a: i, c: 'xyz'[i % 3]! }));
    const { booster } = train({}, new DMatrix(rows, { label: x.map((_, i) => i % 3) }), { numBoostRound: 1 });
    for (const damage of [(enc: unknown[]) => delete enc[1], (enc: unknown[]) => (enc[1] = null)]) {
      const model = JSON.parse(booster.save('json'));
      damage(model.learner.gradient_booster.model.cats.enc);
      assert.throws(() => Booster.load(model), failure('ERR_INVALID_MODEL', /categories to be stored as objects/));
    }
  });

  test('that are damaged are rejected', () => {
    const ubj = multi.save();
    const cases: [Parameters<typeof Booster.load>[0], RegExp][] = [
      ['', /./],
      ['{"learner": 5}', /./],
      ['[1, 2]', /./],
      [ubj.slice(0, 500), /./],
      [Uint8Array.of(1, 2, 3), /neither a JSON nor a UBJSON/],
      [multi.save('json').slice(0, -20), /./],
      [multi.save('json').replace('"left_children":[1', '"left_children":[900'), /./],
      [5 as unknown as string, /Pass a model/],
    ];
    for (const [model, message] of cases) assert.throws(() => Booster.load(model), failure('ERR_INVALID_MODEL', message));
  });

  test('with random damage are rejected or usable', () => {
    const next = numbers(5);
    const pick = (n: number) => Math.floor(next() * n);
    const json = multi.save('json');
    const ubj = multi.save();
    let rejected = 0;
    for (let i = 0; i < 600; ++i) {
      let model: string | Uint8Array;
      if (i % 2 === 0) {
        model = ubj.slice();
        model[pick(model.length)] = pick(256);
      } else {
        const at = pick(json.length);
        model = json.slice(0, at) + '0123456789-.,"[]{}'[pick(18)] + json.slice(at + 1);
      }
      try {
        const b = Booster.load(model);
        b.predict(new DMatrix({ data: new Float32Array(10 * b.numFeatures), shape: [10, b.numFeatures] }, { featureNames: b.featureNames }));
      } catch (e) {
        assert.ok(e instanceof XGBoostError, String((e as Error).stack));
        ++rejected;
      }
    }
    assert.ok(rejected > 100 && rejected < 600);
  });

  test('of a serialized booster continue training as if nothing happened', () => {
    const params: Params = { subsample: 0.5, colsampleBytree: 0.7, seed: 3 };
    const data = matrix();
    const straight = train(params, data, { numBoostRound: 6 }).booster;
    const half = train(params, data, { numBoostRound: 3 }).booster;
    const resumed = Booster.load(half.serialize());
    for (let i = 3; i < 6; ++i) resumed.update(data, i);
    assert.equal(resumed.numBoostedRounds, 6);
    assert.equal(resumed.objective, straight.objective);
    assert.deepEqual(JSON.parse(resumed.saveConfig()).learner.gradient_booster, JSON.parse(straight.saveConfig()).learner.gradient_booster);
  });

  test('keep unicode escapes inside notes', () => {
    const b = new Booster().update(matrix());
    const notes = { json: String.raw`{"name": "\u00e9 \\u0041"}`, path: String.raw`C:\users`, text: 'é "q" \t' };
    for (const [k, v] of Object.entries(notes)) b.attributes.set(k, v);
    const file = b.save('json');
    // XGBoost writes the backslash of an escape once.
    assert.ok(file.includes(String.raw`{\"name\": \"\u00e9 \\\u0041\"}`));
    JSON.parse(file);
    for (const f of [file, b.save()]) assert.deepEqual(Object.fromEntries(Booster.load(f).attributes), notes);
    // Other programs escape letters beyond ASCII.
    const model = train({}, new DMatrix({ columns: { 'tuổi': [1, 2] } }, { label: [1, 2] }), { numBoostRound: 1 }).booster;
    const escaped = model.save('json').replace('tuổi', String.raw`tu\u1ed5i`);
    assert.deepEqual(Booster.load(escaped).featureNames, ['tuổi']);
  });

  test('carry notes', () => {
    const b = plain.copy();
    b.attributes.set('author', 'Trần 🚀');
    b.bestIteration = 3;
    b.bestScore = 0.25;
    const loaded = Booster.load(b.save());
    assert.deepEqual([...loaded.attributes], [['author', 'Trần 🚀'], ['best_iteration', '3'], ['best_score', '0.25']]);
    assert.deepEqual([loaded.bestIteration, loaded.bestScore], [3, 0.25]);
    assert.equal(plain.bestIteration, undefined);
    for (const [k, v] of [['n', 5], ['n', undefined], ['n', new Date()], [1, 'text']] as unknown as [string, string][]) {
      const wrong = plain.copy();
      wrong.attributes.set(k, v);
      for (const save of [() => wrong.save(), () => wrong.save('json'), () => wrong.serialize()]) {
        assert.throws(save, failure('ERR_INVALID_PARAMETER', typeof k === 'string' ? /The attribute `n` has to be text/ : /Names of attributes are text, received number/));
      }
    }
  });
});

describe('training step by step', () => {
  test('equals `train`', () => {
    const data = matrix();
    const booster = new Booster({ maxDepth: 3 });
    for (let i = 0; i < 6; ++i) booster.update(data);
    assert.equal(booster.save('json'), plain.save('json'));
    assert.deepEqual([booster.numBoostedRounds, booster.numFeatures, booster.numOutputs, booster.type], [6, 3, 1, 'gbtree']);
  });

  test('goes on after a round that failed halfway', () => {
    const run = (fails: boolean): string => {
      const d = new DMatrix(x, { label: classes });
      const booster = new Booster({ objective: 'multi:softprob', numClass: 3, nthread: 1 });
      booster.update(d);
      booster.update(d);
      const { histBins } = Dataset.prototype;
      let trees = 0;
      Dataset.prototype.histBins = function (maxBin) {
        if (fails && ++trees === 2) throw new RangeError('Array buffer allocation failed');
        return histBins.call(this, maxBin);
      };
      try {
        if (fails) assert.throws(() => booster.update(d), RangeError);
      } finally {
        Dataset.prototype.histBins = histBins;
      }
      booster.update(d);
      return booster.save('json') + booster.predict(d).join();
    };
    assert.equal(run(true), run(false));
  });

  test('predicts anew after a prediction that failed halfway', () => {
    const data = (): DMatrix => matrix('y', 600);
    const run = (fails: boolean): number[] => {
      const seen = data();
      const other = data();
      const booster = new Booster({ nthread: 1, maxDepth: 3 });
      booster.update(other, 0);
      booster.predict(seen);
      booster.update(other, 1);
      const { load } = RowReader.prototype;
      // The first rows have the new tree by then.
      RowReader.prototype.load = function (begin, end) {
        if (begin > 0) throw new RangeError('Array buffer allocation failed');
        load.call(this, begin, end);
      };
      try {
        if (fails) assert.throws(() => booster.predict(seen), RangeError);
      } finally {
        RowReader.prototype.load = load;
      }
      return [...booster.predict(seen)];
    };
    assert.deepEqual(run(true), run(false));
  });

  test('keeps its margins when a round fails', () => {
    // Most columns have few values. Those that are not sampled can lie behind the last cut, so the margins
    // of the training differ from those of a new prediction, as they do in XGBoost.
    const rows = x.map((row, i) => [...[0, 1, 2, 3].map((c) => ((i + c) % 13 === 0 ? 4 ** ((i + c) % 7) : null)), row[1]!]);
    const kinds = rows.map((_, i) => (i % 13 > 9 || i % 13 === 0 ? 2 : i % 2));
    const run = (fails: boolean): { model: string; margins: number[]; fresh: number[] } => {
      const d = new DMatrix(rows, { label: kinds });
      const booster = new Booster({ objective: 'multi:softprob', numClass: 3, treeMethod: 'approx', subsample: 0.3, minChildWeight: 0, seedPerIteration: true, seed: 2, nthread: 1 });
      const { approxBins } = Dataset.prototype;
      for (let i = 0; i < 4; ++i) {
        booster.update(d, i);
        let trees = 0;
        Dataset.prototype.approxBins = function (...args) {
          if (++trees === 2) throw new RangeError('Array buffer allocation failed');
          return approxBins.apply(this, args);
        };
        try {
          if (fails) assert.throws(() => booster.update(d, i + 1), RangeError);
        } finally {
          Dataset.prototype.approxBins = approxBins;
        }
      }
      const margins = (data: DMatrix): number[] => [...booster.predict(data, { outputMargin: true })];
      return { model: booster.save('json'), margins: margins(d), fresh: margins(new DMatrix(rows)) };
    };
    const one = run(false);
    assert.notDeepEqual(one.margins, one.fresh);
    assert.deepEqual(run(true), one);
  });

  test('takes gradients from outside', () => {
    const data = matrix();
    const squared: CustomObjective = (margins, d) => {
      const target = d.label!;
      return { grad: margins.map((m, i) => m - target[i]!), hess: margins.map(() => 1) };
    };
    const own = new Booster({ maxDepth: 3, baseScore: 0.5 });
    const builtIn = new Booster({ maxDepth: 3, baseScore: 0.5 });
    for (let i = 0; i < 4; ++i) {
      own.update(data, undefined, squared);
      builtIn.update(data);
    }
    assert.deepEqual([...own.predict(x)], [...builtIn.predict(x)]);
    assert.throws(() => own.update(data, squared as unknown as number), failure('ERR_INVALID_PARAMETER', /A loss function comes third/));
    assert.throws(() => own.update(data, 4, 3 as never), failure('ERR_INVALID_PARAMETER', /is a function, received 3/));
    assert.throws(() => own.boost(data, { grad: [1], hess: [1] }), failure('ERR_INVALID_DATA', /need 200 entries/));
  });

  test('evaluates metrics', () => {
    const data = matrix('label');
    const b = train({ objective: 'binary:logistic', evalMetric: ['auc', 'error@0.7'] }, data, { numBoostRound: 3 }).booster;
    const scores = b.evaluate(data, { rows: (p) => p.length });
    assert.deepEqual(Object.keys(scores), ['auc', 'error@0.7', 'rows']);
    assert.ok(scores.auc! > 0.9 && scores.rows === 200);
    assert.throws(() => b.evaluate(data, { own: 1 as never }), failure('ERR_INVALID_PARAMETER', /The metric "own" is a function/));
    assert.throws(() => b.evaluate(data, { auc: () => 1 }), failure('ERR_INVALID_PARAMETER', /exists already/));
  });

  test('refuses data that does not fit', () => {
    const b = new Booster().update(matrix());
    assert.throws(() => b.update(new DMatrix([[1, 2]], { label: [1] })), failure('ERR_FEATURE_MISMATCH', /./));
    assert.throws(() => new Booster().update(new DMatrix([[1, 2]])), failure('ERR_INVALID_DATA', /label/));
    assert.throws(() => new Booster().update([[1]] as unknown as DMatrix), failure('ERR_INVALID_DATA', /need a `DMatrix`/));
    assert.throws(
      () => new Booster({ objective: 'binary:logistic' }).update(new DMatrix([[1], [2]], { label: [0, 2] })),
      failure('ERR_INVALID_DATA', /./),
    );
  });
});

describe('inspection', () => {
  const named = train(
    { maxDepth: 2, minChildWeight: 0 },
    new DMatrix({ columns: { size: x.map((r) => r[0]!), kind: x.map((r) => (r[1]! > 0 ? 'new' : 'old')) } }, { label: y }),
    { numBoostRound: 2 },
  ).booster;

  test('feature importance', () => {
    const weight = named.featureImportance('weight');
    const total = named.featureImportance('total_gain');
    const gain = named.featureImportance();
    for (const f of Object.keys(gain)) assert.ok(Math.abs(gain[f]! * weight[f]! - total[f]!) < 1e-2 * total[f]!);
    assert.throws(() => named.featureImportance('best' as 'gain'), failure('ERR_INVALID_PARAMETER', /Available: /));
  });

  test('dumps and tables list the same nodes', () => {
    const table = named.treeTable();
    assert.equal(named.dump().join('').trimEnd().split('\n').length, table.length);
    const root = table[0]!;
    assert.deepEqual([root.id, root.feature], ['0-0', 'size']);
    assert.ok(table.some((r) => r.categories !== null || r.feature === null));
    assert.equal(JSON.parse(named.dump({ format: 'json', withStats: true })[0]!).split, 'size');
    assert.match(named.dump({ format: 'dot', style: { rankdir: 'LR' } })[0]!, /^digraph {\n    graph \[ rankdir=LR \]/);
    assert.throws(() => named.dump({ format: 'xml' as 'dot' }), /dumped as "text", "json" or "dot", received "xml"/);
    assert.throws(() => named.dump({ withstats: true } as object), /Did you mean `withStats`/);
    assert.throws(() => named.dump({ style: { rankDir: 'LR' } as object }), /Did you mean `rankdir`/);
  });

  test('linear models have coefficients', () => {
    const { booster } = train({ booster: 'gblinear', learningRate: 0.5 }, new DMatrix(x, { label: x.map((r) => 3 * r[0]! - r[2]! + 1) }), {
      numBoostRound: 200,
    });
    const { weights, bias } = booster.coefficients;
    [3, 0, -1].forEach((w, i) => assert.ok(Math.abs(weights[i]! - w) < 0.02));
    const row = x[7]!;
    const margin = row.reduce((sum, v, f) => sum + v * weights[f]!, bias[0]! + booster.intercept[0]!);
    assert.ok(Math.abs(margin - booster.predict([row])[0]!) < 1e-5);
    // Every digit of the model, not only those of its text form.
    const { model } = JSON.parse(booster.save('json')).learner.gradient_booster;
    assert.deepEqual([...weights, ...bias], model.weights.map(Math.fround));
    assert.throws(() => booster.treeTable(), failure('ERR_UNSUPPORTED', /no trees/));
    assert.throws(() => plain.coefficients, failure('ERR_UNSUPPORTED', /gblinear/));
  });

  test('names and types are lists of text', () => {
    const b = plain.copy();
    for (const wrong of ['abc', 5, {}] as unknown as 'q'[][]) {
      assert.throws(() => (b.featureNames = wrong), failure('ERR_INVALID_DATA', /Feature names are an array/));
      assert.throws(() => (b.featureTypes = wrong), failure('ERR_INVALID_DATA', /Feature types are an array/));
    }
    const named = { columns: { a: [1, 2], b: [3, 4] } };
    for (const data of [[[1, 2, 3]], named, [{ a: 1, b: 2 }]]) {
      for (const wrong of ['abc', 5, true, new Map([['a', 'q']])] as unknown as 'q'[][]) {
        assert.throws(() => new DMatrix(data, { featureNames: wrong }), failure('ERR_INVALID_DATA', /Feature names are an array/));
        assert.throws(() => new DMatrix(data, { featureTypes: wrong }), failure('ERR_INVALID_DATA', /Feature types are an array/));
      }
    }
    for (const wrong of ['ab', 5] as unknown as string[][]) {
      assert.throws(() => new XGBRegressor({ featureNames: wrong }).fit(named, [1, 2]), failure('ERR_INVALID_DATA', /Feature names are an array/));
    }
    assert.throws(() => (b.featureTypes = ['q', 'q', 'number' as 'q']), failure('ERR_INVALID_DATA', /Unknown feature type "number"/));
  });

  test('linear models predict with all rounds', () => {
    const data = new DMatrix(x, { label: x.map((r) => r[0]!) });
    const { booster } = train({ booster: 'gblinear' }, data, { numBoostRound: 5 });
    const all = [...booster.predict(x)];
    for (const iterationRange of [[0, 0], [0, 5], 'best'] as const) assert.deepEqual([...booster.predict(x, { iterationRange })], all);
    const refused = failure('ERR_UNSUPPORTED', /weights of its last round/);
    for (const iterationRange of [[0, 2], [1, 5]] as const) {
      assert.throws(() => booster.predict(x, { iterationRange }), refused);
      assert.throws(() => booster.predictContributions(x, { iterationRange }), refused);
    }
    assert.throws(() => booster.predict(x, { iterationRange: [0, 9] }), failure('ERR_INVALID_PARAMETER', /Rounds 0 to 9 are out of range, the model has 5/));
    booster.bestIteration = 2;
    assert.throws(() => booster.predict(x, { iterationRange: 'best' }), failure('ERR_UNSUPPORTED', /or train a model of 3 rounds\./));
    // Files of XGBoost 1.3 do not tell the number of rounds.
    const json = JSON.parse(booster.save('json'));
    delete json.learner.gradient_booster.model.boosted_rounds;
    const old = Booster.load(JSON.stringify(json));
    assert.deepEqual([...old.predict(x)], all);
    assert.throws(() => old.predict(x, { iterationRange: [0, 1] }), failure('ERR_UNSUPPORTED', /Leave out `iterationRange`, or train a model of 1 round\./));
    const model = new XGBRegressor({ booster: 'gblinear', nEstimators: 5 }).fit(x, x.map((r) => r[0]!));
    model.booster.bestIteration = 2;
    assert.deepEqual([...model.predict(x)], all);
    assert.throws(() => model.predict(x, { iterationRange: [0, 2] }), refused);
  });

  test('linear models tell which number of rounds is best', () => {
    const notices: string[] = [];
    const previous = setWarningHandler((text) => notices.push(text));
    const run = (o: Params): { bestIteration: number | undefined; booster: Booster } => {
      const valid = new DMatrix(x, { label: x.map((r) => r[0]! * 0.2) });
      return train({ booster: 'gblinear', ...o }, new DMatrix(x, { label: x.map((r) => r[0]!) }), { numBoostRound: 50, evals: { valid }, earlyStoppingRounds: 3 });
    };
    try {
      const { bestIteration, booster } = run({});
      assert.ok(bestIteration! + 1 < booster.numBoostedRounds);
      assert.deepEqual(notices.map((n) => n.match(/after (\d+) of the (\d+) rounds/)!.slice(1).map(Number)), [[bestIteration! + 1, booster.numBoostedRounds]]);
      run({ verbosity: 0 });
      run({ booster: 'gbtree' });
      // The last round is the best one here.
      const same = matrix();
      const last = train({ booster: 'gblinear' }, same, { numBoostRound: 4, evals: { same }, earlyStoppingRounds: 3 });
      assert.deepEqual([last.bestIteration, last.booster.numBoostedRounds], [3, 4]);
      assert.equal(notices.length, 1);
    } finally {
      setWarningHandler(previous);
    }
  });

  test('linear models share the first intercept', () => {
    const label = x.map((r) => 3 * r[0]! - r[2]! + 1);
    const params: Params = { booster: 'gblinear', updater: 'coord_descent', objective: 'reg:quantileerror', quantileAlpha: [0.2, 0.5, 0.9] };
    const { booster } = train(params, new DMatrix(x, { label }), { numBoostRound: 5 });
    const { weights, bias } = booster.coefficients;
    const row = x[3]!;
    const got = booster.predict([row]);
    for (let k = 0; k < 3; ++k) {
      const margin = row.reduce((sum, v, f) => sum + v * weights.get(f, k)!, bias[k]! + booster.intercept[0]!);
      assert.ok(Math.abs(margin - got.get(0, k)!) < 1e-5);
    }
  });

  test('copies and slices are independent', () => {
    const copy = plain.copy();
    copy.update(matrix());
    assert.deepEqual([copy.numBoostedRounds, plain.numBoostedRounds], [7, 6]);
    assert.equal(plain.slice(1, 6, 2).numBoostedRounds, 3);
    assert.equal(plain.slice().save('json'), plain.save('json'));
  });
});

test('names can be set and are checked', () => {
  const b = plain.copy();
  b.featureNames = ['a', 'b', 'c'];
  assert.deepEqual(Object.keys(b.featureImportance('weight')).sort(), ['a', 'b', 'c']);
  assert.throws(() => (b.featureNames = ['a']), failure('ERR_INVALID_DATA', /Expected 3 feature names/));
  assert.throws(() => (b.featureNames = []), failure('ERR_INVALID_DATA', /Expected 3 feature names/));
  b.featureNames = null;
  assert.equal(b.featureNames, null);
  b.featureNames = undefined as unknown as null;
  assert.equal(b.featureNames, null);
  assert.throws(() => new DMatrix([{ a: 1 }], { featureNames: [] }), failure('ERR_INVALID_DATA', /`featureNames` is empty/));
});

test('labels are optional only for predictions', () => {
  const empty: MatrixInput = [];
  assert.equal(new DMatrix(empty).numRows, 0);
  assert.throws(() => train({}, new DMatrix(empty, { label: [] })), failure('ERR_INVALID_DATA', /./));
  assert.ok(label.length === 200);
});
