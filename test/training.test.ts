import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import {
  Booster,
  checkpoint,
  cv,
  cvAsync,
  DMatrix,
  earlyStopping,
  learningRateSchedule,
  logEvaluation,
  train,
  trainAsync,
  type Callback,
  type CustomMetric,
  type CustomObjective,
  type CvOptions,
  type EarlyStoppingOptions,
  type GradientPair,
  type Params,
  type TrainOptions,
} from '../src/index.ts';
import { failure, matrix, problem } from './support/data.ts';

const dtrain = matrix('label', 200, 1);
const dvalid = matrix('label', 100, 2);
const params: Params = { objective: 'binary:logistic', learningRate: 0.8 };

describe('train', () => {
  test('later updates check replacement labels before adding a round', () => {
    const cases: [Params, number, RegExp][] = [
      [{ objective: 'multi:softprob', numClass: 3 }, 1.5, /integers from 0 to 2.*Found 1\.5/],
      [{ objective: 'multi:softmax', numClass: 3 }, 3, /integers from 0 to 2.*Found 3/],
      [{ objective: 'binary:logistic' }, 2, /in \[0, 1\]/],
      [{ objective: 'binary:hinge' }, 0.5, /0 or 1/],
      [{ objective: 'reg:gamma' }, 0, /positive/],
      [{ objective: 'count:poisson' }, -1, /non-negative/],
      [{ objective: 'reg:tweedie' }, -1, /non-negative/],
      [{ objective: 'reg:squaredlogerror' }, -1, /greater than -1/],
    ];
    for (const [settings, bad, message] of cases) {
      const data = new DMatrix([[0], [1], [2], [3]], { label: [1, 1, 1, 1] });
      const booster = new Booster(settings).update(data);
      data.set({ label: [1, 1, 1, bad] });
      assert.throws(() => booster.update(data), failure('ERR_INVALID_DATA', message));
      assert.equal(booster.numBoostedRounds, 1);
      booster.update(data.set({ label: [1, 1, 1, 1] }));
      assert.equal(booster.numBoostedRounds, 2);
    }
  });

  test('rejecting labels leaves the next DART round reproducible', () => {
    const x = Array.from({ length: 64 }, (_, i) => [i]);
    const label = x.map((_, i) => Number(i > 31));
    const data = new DMatrix(x, { label });
    const booster = new Booster({ objective: 'binary:logistic', booster: 'dart', rateDrop: 0.5, seed: 42, nthread: 1 });
    for (let i = 0; i < 5; ++i) {
      booster.update(data);
    }
    const expected = booster.copy().update(data).save();
    const invalid = new DMatrix(x, { label: [2, ...label.slice(1)] });
    assert.throws(() => booster.update(invalid), failure('ERR_INVALID_DATA', /in \[0, 1\]/));
    assert.deepEqual(booster.update(data).save(), expected);
  });

  test('multiclass metrics reject invalid class IDs even when all classes are present', () => {
    const x = [[0], [1], [2], [3]];
    const data = new DMatrix(x, { label: [0, 1, 2, 0] });
    const valid = new DMatrix(x, { baseMargin: [[6, 0, 0], [0, 6, 0], [0, 0, 6], [6, 0, 0]] });
    const metrics: Params['evalMetric'][] = ['merror', 'mlogloss', 'auc', 'aucpr', ['aucpr', 'auc'], ['auc', 'aucpr']];
    for (const evalMetric of metrics) {
      const settings = { objective: 'multi:softprob', numClass: 3, evalMetric } as const;
      const { booster } = train(settings, data, { numBoostRound: 0 });
      for (const bad of [-0.5, 1.5, -1, 3]) {
        valid.set({ label: [0, 1, 2, bad] });
        assert.throws(() => booster.evaluate(valid), failure('ERR_INVALID_DATA', /integers from 0 to 2/));
      }
    }
  });

  test('class IDs valid for one model can be out of range for another', () => {
    const data = new DMatrix([[0], [1], [2]], { label: [0, 1, 2] });
    const model = (numClass: number) => new Booster({ objective: 'multi:softprob', numClass, baseScore: 0, evalMetric: 'auc' });
    model(3).update(data);
    const binary = model(2).update(data.slice([0, 1]));
    assert.throws(() => binary.evaluate(data), failure('ERR_INVALID_DATA', /integers from 0 to 1.*Found 2/));
    assert.throws(() => binary.update(data), failure('ERR_INVALID_DATA', /integers from 0 to 1.*Found 2/));
  });

  test('one-hot splits keep the first winning category and missing direction', () => {
    const x = [[0], [0], [1], [1], [33], [33], [NaN], [NaN]];
    const leaves = (label: number[]): number[] => {
      const data = new DMatrix(x.slice(0, label.length), { label, featureTypes: ['c'] });
      const { booster } = train({ maxDepth: 1 }, data, { numBoostRound: 1 });
      return [...booster.predictLeaf([[0], [1], [2], [33], [NaN]])];
    };
    // Without any missing rows the two directions tie. Category 33 is in the second word.
    assert.deepEqual(leaves([0, 0, 0, 0, 1, 1]), [1, 1, 1, 2, 1]);
    assert.deepEqual(leaves([0, 0, 0, 0, 1, 1, 0, 0]), [1, 1, 1, 2, 1]);
    assert.deepEqual(leaves([0, 0, 0, 0, 1, 1, 1, 1]), [1, 1, 1, 2, 2]);
    // An empty category can isolate missing rows. The first such code is 2.
    assert.deepEqual(leaves([0, 0, 0, 0, 0, 0, 1, 1]), [1, 1, 2, 1, 2]);
  });

  test('reusing histograms matches resetting between trees across layouts and cache limits', () => {
    const { x, y } = problem(800, 9);
    const dense = new DMatrix(x, { label: y });
    const sparse = (f: number) => new DMatrix(x.map((row, r) =>
      row.map((v, j) => (r % 4 === 0 && j === f ? v : NaN))), { label: y });
    const a = sparse(0);
    const b = sparse(2);
    const run = (reset: boolean) => {
      const model = new Booster({ nthread: 1, maxDepth: 5, maxBin: 32, colsampleBytree: 0.8, seed: 4 });
      for (const data of [dense, dense, a, a, b, b, dense, dense]) {
        if (reset) {
          model.reset();
        }
        model.setParams({ maxCachedHistNode: model.numBoostedRounds % 2 === 0 ? 128 : 2 });
        model.update(data);
      }
      return model.save();
    };
    assert.deepEqual(run(false), run(true));
  });

  test('equal gains across empty bins keep the first threshold in each scan direction', () => {
    const x = [[0], [1], [2], [3], [4], [NaN]];
    const data = new DMatrix(x, { label: [0, 0, 0, 0, 0, 0] });
    const leaves = (grad: number[]) => {
      const { booster } = train({ maxDepth: 1, minChildWeight: 2 }, data, {
        numBoostRound: 1,
        customObjective: () => ({ grad, hess: grad.map((g) => Number(g !== 0)) }),
      });
      return [...booster.predictLeaf(data)];
    };
    assert.deepEqual(leaves([-4, -4, 0, 0, 4, 4]), [1, 1, 2, 2, 2, 2]);
    assert.deepEqual(leaves([-4, 0, 0, 4, 4, -4]), [1, 1, 1, 2, 2, 1]);
  });

  test('returns the history of all data sets', () => {
    const { history, bestIteration, booster } = train({ ...params, evalMetric: ['error', 'auc'] }, dtrain, {
      numBoostRound: 7,
      evals: { train: dtrain, valid: dvalid },
    });
    assert.deepEqual(Object.keys(history), ['train', 'valid']);
    assert.deepEqual(Object.keys(history.valid), ['error', 'auc']);
    assert.equal(history.valid.auc!.length, 7);
    assert.equal(bestIteration, undefined);
    assert.equal(booster.numBoostedRounds, 7);
    assert.deepEqual(train(params, dtrain).history, {});
  });

  test('stops early and predicts with the best round', () => {
    const { booster, history, bestIteration, bestScore } = train(params, dtrain, {
      numBoostRound: 200,
      evals: { valid: dvalid },
      earlyStoppingRounds: 5,
    });
    const scores = history.valid.logloss!;
    assert.equal(bestScore, Math.min(...scores));
    assert.equal(bestIteration, scores.indexOf(bestScore!));
    assert.equal(scores.length, bestIteration! + 6);
    const best = booster.predict(dvalid, { iterationRange: 'best' });
    assert.deepEqual([...best], [...booster.predict(dvalid, { iterationRange: [0, bestIteration! + 1] })]);
    assert.notDeepEqual([...best], [...booster.predict(dvalid)]);
  });

  test('continues a model without changing it', () => {
    const first = train(params, dtrain, { numBoostRound: 4 }).booster;
    const text = first.save('json');
    const more = train(params, dtrain, { numBoostRound: 3, xgbModel: first }).booster;
    assert.equal(first.save('json'), text);
    assert.equal(more.numBoostedRounds, 7);
    assert.equal(more.save('json'), train(params, dtrain, { numBoostRound: 7 }).booster.save('json'));
    assert.equal(train(params, dtrain, { numBoostRound: 3, xgbModel: first.save() }).booster.numBoostedRounds, 7);
  });

  test('uses custom objectives and metrics', () => {
    const { x, y } = problem();
    const { history } = train({ evalMetric: 'rmse' }, new DMatrix(x, { label: y }), {
      numBoostRound: 5,
      evals: { train: new DMatrix(x, { label: y }) },
      customObjective: (m, d) => ({ grad: m.map((v, i) => v - d.label![i]!), hess: m.map(() => 1) }),
      customMetrics: { mse: (p, d) => p.reduce((s, v, i) => s + (v - d.label![i]!) ** 2, 0) / p.length },
    });
    history.train.mse!.forEach((v, i) => assert.ok(Math.abs(v - history.train.rmse![i]! ** 2) < 1e-5));
  });

  test('gives loss functions and metrics of its own fresh labels', () => {
    const { x, y } = problem();
    const seen: number[] = [];
    const customObjective: CustomObjective = (m, d) => {
      const label = d.label!;
      seen.push((label[0]! += 1));
      return { grad: m.map((v, i) => v - y[i]!), hess: m.map(() => 1) };
    };
    const score: CustomMetric = (_, d) => (d.label![0]! += 1);
    const data = new DMatrix(x, { label: y });
    const { history } = train({}, data, { numBoostRound: 3, evals: { data }, customObjective, customMetrics: { a: score, b: score } });
    const next = Math.fround(Math.fround(y[0]!) + 1);
    assert.deepEqual([seen, history.data.a, history.data.b], [[next, next, next], [next, next, next], [next, next, next]]);
  });

  test('settles on a metric without evaluation sets', () => {
    const metrics = (b: Booster): string[] => (JSON.parse(b.saveConfig()) as { learner: { metrics: { name: string }[] } }).learner.metrics.map((m) => m.name);
    const { booster } = train(params, dtrain, { numBoostRound: 1 });
    assert.deepEqual(metrics(booster), ['logloss']);
    assert.deepEqual(metrics(train({ ...params, evalMetric: 'auc' }, dtrain, { numBoostRound: 1 }).booster), ['auc']);
    assert.deepEqual(metrics(new Booster(params).update(dtrain)), []);
  });

  test('explains mistakes', () => {
    assert.throws(() => train(params, [[1]] as unknown as DMatrix), failure('ERR_INVALID_DATA', /needs a `DMatrix`/));
    assert.throws(() => train(params, dtrain, { evals: { a: [] as unknown as DMatrix } }), failure('ERR_INVALID_DATA', /"a"/));
    assert.throws(() => train(params, dtrain, { numBoostRound: 1.5 }), failure('ERR_INVALID_PARAMETER', /`numBoostRound` is a whole number of at least 0, received 1.5/));
    assert.throws(() => train(params, dtrain, { verboseEval: 2.5 }), failure('ERR_INVALID_PARAMETER', /`verboseEval` is a boolean or the number of rounds between two lines, received 2.5/));
    const word = { earlyStoppingRounds: 'yes' as unknown as number };
    assert.throws(() => train(params, dtrain, word), failure('ERR_INVALID_PARAMETER', /`earlyStoppingRounds` is a whole number of at least 0, received "yes"/));
    assert.throws(() => train(params, dtrain, { earlyStoppingRounds: 3 }), failure('ERR_INVALID_PARAMETER', /at least one data set/));
    const wrong = { numBoostRounds: 3 } as TrainOptions;
    assert.throws(() => train(params, dtrain, wrong), failure('ERR_INVALID_PARAMETER', /`train` has no option `numBoostRounds`.*`numBoostRound`/));
    // Names of the Python package.
    const booster = train(params, dtrain, { numBoostRound: 1 }).booster;
    const python: [name: string, message: RegExp, run: (o: object) => unknown][] = [
      ['obj', /It is called `customObjective` here/, (o) => train(params, dtrain, o)],
      ['evals_result', /result of `train` has the scores as `history`/, (o) => train(params, dtrain, o)],
      ['feval', /It is called `customMetrics` here/, (o) => cv(params, dtrain, o)],
      ['pred_contribs', /method `predictContributions`/, (o) => booster.predict(dtrain, o)],
      ['ntreeLimit', /It is called `iterationRange` here/, (o) => booster.predict(dtrain, o)],
      ['output_margin', /Did you mean `outputMargin`/, (o) => booster.predict(dtrain, o)],
      ['output_margin', /an option of `predict` of a `Booster`/, (o) => booster.predictLeaf(dtrain, o)],
      ['data_name', /It is called `data` here/, (o) => earlyStopping({ rounds: 2, ...o })],
      ['metricName', /It is called `metric` here/, (o) => earlyStopping({ rounds: 2, ...o })],
      ['feval', /no option `feval`\.$/, (o) => booster.dump(o)],
    ];
    for (const [name, message, run] of python) assert.throws(() => run({ [name]: 1 }), failure('ERR_INVALID_PARAMETER', message));
    assert.throws(() => train(params, dtrain, { evals: { 7: dtrain } }), failure('ERR_INVALID_PARAMETER', /Rename "7"/));
    const list = { evals: [dtrain] as unknown as Record<string, DMatrix> };
    assert.throws(() => train(params, dtrain, list), failure('ERR_INVALID_PARAMETER', /`evals` is an object with a name/));
    const places: [object, RegExp][] = [
      [{ nEstimators: 5 }, /`nEstimators` is no parameter of the model.*`numBoostRound`/],
      [{ n_estimators: 5 }, /`n_estimators` is no parameter of the model.*`numBoostRound`/],
      [{ earlyStoppingRounds: 5 }, /option of `train`/],
      [{ enableCategorical: true }, /categorical without it/],
    ];
    for (const [p, message] of places) assert.throws(() => train(p, dtrain), failure('ERR_INVALID_PARAMETER', message));
    const unlabeled = new DMatrix(problem().x);
    assert.throws(() => train(params, dtrain, { evals: { valid: unlabeled } }), failure('ERR_INVALID_DATA', /need data with labels/));
    const wrongCallbacks: [unknown, RegExp][] = [
      [5, /`callbacks` is an array/],
      [[() => true], /Entry 0 of `callbacks` has none of the hooks/],
      [[{ afterRound: () => false }, null], /Entry 1/],
    ];
    for (const [callbacks, message] of wrongCallbacks) {
      assert.throws(() => train(params, dtrain, { callbacks: callbacks as Callback[] }), failure('ERR_INVALID_PARAMETER', message));
    }
    const name = { customObjective: 'abc' as never };
    assert.throws(() => train(params, dtrain, name), failure('ERR_INVALID_PARAMETER', /`customObjective` is a function/));
    const broken = { customObjective: () => [1, 2] as unknown as GradientPair };
    assert.throws(() => train(params, dtrain, broken), failure('ERR_INVALID_DATA', /`\{ grad, hess \}`/));
    const text = { evals: { dtrain }, customMetrics: { m: () => 'x' as unknown as number } };
    assert.throws(() => train(params, dtrain, text), failure('ERR_INVALID_DATA', /"m" returned a value of type string/));
  });

  test('names of object members are ordinary names', () => {
    const { history } = train(params, dtrain, {
      numBoostRound: 2,
      evals: { constructor: dvalid, ['__proto__']: dtrain },
      customMetrics: { toString: () => 1 },
      callbacks: [earlyStopping({ rounds: 5, maximize: true })],
    });
    assert.deepEqual(Object.keys(history), ['constructor', '__proto__']);
    assert.deepEqual(history.constructor.toString as unknown, [1, 1]);
  });

  test('without rounds gives the intercept', () => {
    const { x, y } = problem();
    const { booster } = train({}, new DMatrix(x, { label: y }), { numBoostRound: 0 });
    const mean = y.reduce((a, v) => a + v) / y.length;
    for (const b of [booster, Booster.load(booster.save())]) {
      assert.equal(b.numBoostedRounds, 0);
      assert.ok(b.predict(x).every((v) => Math.abs(v - mean) < 1e-5));
    }
  });

  test('columns of weight 0 stay out of samples', () => {
    const { x, y } = problem();
    const d = new DMatrix(x, { label: y, featureWeights: [0, 0, 1], featureNames: ['a', 'b', 'c'] });
    const { booster } = train({ colsampleBynode: 0.3 }, d, { numBoostRound: 5 });
    assert.deepEqual(Object.keys(booster.featureImportance('weight')), ['c']);
  });

  test('gradient sampling keeps the same rows and weights across the radix sort cutoff', () => {
    // Keep the sample size fixed and pad with zero gradients after the rows that can be sampled.
    const run = (n: number, first = 0): Booster => {
      const data = new DMatrix(Array.from({ length: n }, (_, i) => [i % 11]));
      const grad = Float32Array.from({ length: n }, (_, i) => (i < 1199 ? ((i % 11) - 5) * ((i * 17) % 47) / 47 : -0));
      const hess = Float32Array.from({ length: n }, (_, i) => (i < 1199 ? 1 + (i % 3) / 3 : 0));
      grad[0] = first;
      const booster = new Booster({ baseScore: 0, maxDepth: 2, seed: 3, subsample: 600 / n, samplingMethod: 'gradient_based' });
      for (let i = 0; i < 3; ++i) {
        booster.boost(data, { grad, hess });
      }
      return booster;
    };
    const small = run(1199);
    assert.notEqual(small.predict([[3]])[0], 0);
    assert.deepEqual(run(1200).save(), small.save());
    assert.deepEqual(run(5000).save(), small.save());
    // The reference sort leaves this NaN inside the prefix used for the threshold.
    assert.equal(run(5000, NaN).predict([[3]])[0], 0);
  });

  test('continuing looks for a new best round', () => {
    const options = { numBoostRound: 200, evals: { valid: dvalid }, earlyStoppingRounds: 2 };
    const first = train({ ...params, learningRate: 1 }, dtrain, options).booster;
    assert.notEqual(first.bestIteration, undefined);
    const more = train(params, dtrain, { numBoostRound: 3, xgbModel: first }).booster;
    assert.equal(more.bestIteration, undefined);
    assert.equal(more.predictLeaf(dvalid, { iterationRange: 'best' }).shape[1], first.numBoostedRounds + 3);
  });
});

describe('callbacks', () => {
  test('run in order and can stop training', () => {
    const calls: string[] = [];
    const spy: Callback = {
      beforeTraining: () => void calls.push('start'),
      beforeRound: (c) => void calls.push(`before ${c.round}`),
      afterRound: (c) => (calls.push(`after ${c.round}`), c.round === 1),
      afterTraining: () => void calls.push('end'),
    };
    const { booster } = train(params, dtrain, { callbacks: [spy] });
    assert.deepEqual(calls, ['start', 'before 0', 'after 0', 'before 1', 'after 1', 'end']);
    assert.equal(booster.numBoostedRounds, 2);
  });

  test('early stopping by data set, metric and direction', () => {
    const run = (o: Parameters<typeof earlyStopping>[0]) =>
      train({ ...params, evalMetric: ['auc', 'logloss'] }, dtrain, {
        numBoostRound: 60,
        evals: { valid: dvalid, train: dtrain },
        callbacks: [earlyStopping(o)],
      });
    const auc = run({ rounds: 5, data: 'valid', metric: 'auc' });
    assert.equal(auc.bestScore, Math.max(...auc.history.valid.auc!));
    const saved = run({ rounds: 5, data: 'valid', saveBest: true });
    assert.equal(saved.booster.numBoostedRounds, saved.bestIteration! + 1);
    assert.equal(run({ rounds: 3, data: 'valid', minDelta: 10 }).history.valid.auc!.length, 4);
    assert.throws(() => run({ rounds: 5, data: 'test' }), failure('ERR_INVALID_PARAMETER', /"test", but `evals` has "valid", "train"/));
    assert.throws(() => run({ rounds: 5, metric: 'rmse' }), failure('ERR_INVALID_PARAMETER', /"rmse"/));
    assert.throws(() => earlyStopping({ rounds: -1 }), failure('ERR_INVALID_PARAMETER', /`rounds`/));
  });

  test('early stopping asks for the direction of own metrics', () => {
    let calls = 0;
    const run = (maximize?: boolean) =>
      train(params, dtrain, {
        numBoostRound: 30,
        evals: { valid: dvalid },
        customMetrics: { mapped: () => ++calls },
        earlyStoppingRounds: 4,
        maximize,
      });
    assert.throws(() => run(), failure('ERR_INVALID_PARAMETER', /"mapped" of your own. Set `maximize`/));
    assert.equal(run(true).history.valid.mapped!.length, 30);
    assert.equal(run(false).history.valid.mapped!.length, 5);
  });

  test('learning rate schedules', () => {
    const fixed = train({ learningRate: 0.1 }, matrix(), { numBoostRound: 3 }).booster.save('json');
    for (const rates of [[0.1, 0.1, 0.1], () => 0.1]) {
      const callbacks = [learningRateSchedule(rates)];
      assert.equal(train({ learningRate: 0.9 }, matrix(), { numBoostRound: 3, callbacks }).booster.save('json'), fixed);
    }
    const short = { numBoostRound: 3, callbacks: [learningRateSchedule([0.1])] };
    assert.throws(() => train({}, matrix(), short), failure('ERR_INVALID_PARAMETER', /1 entries, round 1/));
    assert.throws(() => learningRateSchedule(0.1 as unknown as number[]), failure('ERR_INVALID_PARAMETER', /a function of the round or a list/));
  });

  test('check their options', () => {
    assert.throws(() => logEvaluation({ every: 2 } as object), failure('ERR_INVALID_PARAMETER', /`logEvaluation` has no option `every`/));
    assert.throws(() => logEvaluation(5 as unknown as object), failure('ERR_INVALID_PARAMETER', /options of `logEvaluation` are an object/));
    assert.throws(() => logEvaluation({ period: 0 }), failure('ERR_INVALID_PARAMETER', /`period` is a whole number of at least 1, received 0/));
    assert.throws(() => earlyStopping({} as EarlyStoppingOptions), failure('ERR_INVALID_PARAMETER', /needs the option `rounds`/));
    assert.throws(() => earlyStopping({ rounds: 2.5 }), failure('ERR_INVALID_PARAMETER', /`rounds` is a whole number/));
    assert.throws(() => checkpoint(3, null as never), failure('ERR_INVALID_PARAMETER', /a function that saves the model/));
  });

  test('logging and checkpoints', () => {
    const lines: string[] = [];
    const saved: [number, number][] = [];
    train(params, dtrain, {
      numBoostRound: 6,
      evals: { valid: dvalid },
      callbacks: [
        logEvaluation({ period: 4, logger: (l) => lines.push(l) }),
        checkpoint(2, (booster, round) => saved.push([round, booster.numBoostedRounds])),
      ],
    });
    assert.deepEqual(lines.map((l) => l.slice(0, 18)), ['[0]\tvalid-logloss:', '[4]\tvalid-logloss:', '[5]\tvalid-logloss:']);
    assert.match(lines[0]!, /:\d\.\d{5}$/);
    assert.deepEqual(saved, [[1, 2], [3, 4], [5, 6]]);
  });
});

describe('cached margins', () => {
  const { x, y } = problem();
  const quadratic = (seen: (round: number) => void) => {
    let round = 0;
    return (m: Float32Array, d: DMatrix): GradientPair => {
      seen(round++);
      return { grad: m.map((v, i) => v - d.label![i]!), hess: m.map(() => 1) };
    };
  };

  test('survive predictions of other rounds inside of an objective', () => {
    const run = (peek: boolean): string => {
      const d = new DMatrix(x, { label: y });
      const booster = new Booster({ baseScore: 0 });
      const objective = quadratic((round) => {
        if (peek && round > 1) booster.predict(d, { iterationRange: [0, round - 1] });
      });
      for (let i = 0; i < 6; ++i) booster.update(d, i, objective);
      return booster.save('json');
    };
    assert.equal(run(true), run(false));
  });

  test('of data that joins later are complete', () => {
    const first = new DMatrix(x, { label: y });
    const later = new DMatrix(x, { label: y });
    const booster = train({}, first, { numBoostRound: 4 }).booster;
    booster.boost(later, { grad: y.map((v) => -v), hess: y.map(() => 1) });
    assert.deepEqual([...booster.predict(later)], [...booster.predict(x)]);
    booster.update(later);
    assert.deepEqual([...booster.predict(later)], [...booster.predict(x)]);
  });
});

describe('updating a finished model', () => {
  test('keeps the weights of dropout', () => {
    const { x, y } = problem();
    const d = new DMatrix(x, { label: y });
    const dart: Params = { booster: 'dart', rateDrop: 0.5, seed: 3 };
    const { booster } = train(dart, d, { numBoostRound: 6 });
    const weights = (b: Booster): number[] => JSON.parse(b.save('json')).learner.gradient_booster.model.weight_drop;
    const update: Params = { ...dart, processType: 'update', updater: 'refresh', refreshLeaf: false };
    const all = train(update, d, { numBoostRound: 6, xgbModel: booster }).booster;
    assert.deepEqual(weights(all), weights(booster));
    assert.deepEqual([...Booster.load(all.save()).predict(x)], [...booster.predict(x)]);
    const some = train(update, d, { numBoostRound: 4, xgbModel: booster }).booster;
    assert.deepEqual(weights(some), weights(booster).slice(0, 4));
    assert.deepEqual([...Booster.load(some.save()).predict(x)], [...booster.predict(x, { iterationRange: [0, 4] })]);
  });
});

describe('cv', () => {
  test('averages over folds', () => {
    const r = cv(params, dtrain, { numBoostRound: 5, nfold: 4, metrics: 'error', stratified: true });
    assert.deepEqual([r.numRounds, r.boosters.length, r.test.error!.mean.length, r.train.error!.std.length], [5, 4, 5, 5]);
    assert.equal(r.bestIteration, undefined);
  });

  test('ends at the best round with early stopping', () => {
    const r = cv(params, dtrain, { numBoostRound: 100, earlyStoppingRounds: 5 });
    const { mean } = r.test.logloss!;
    assert.equal(mean.length, r.numRounds);
    assert.equal(r.bestIteration, r.numRounds - 1);
    assert.equal(r.bestScore, Math.min(...mean));
  });

  test('takes own folds and prepares data per fold', () => {
    const rows = Array.from({ length: 200 }, (_, i) => i);
    const folds = [0, 1].map((k) => ({ train: rows.filter((r) => r % 2 !== k), test: rows.filter((r) => r % 2 === k) }));
    const sizes: number[] = [];
    const r = cv(params, dtrain, {
      folds,
      numBoostRound: 2,
      preprocess: (a, b, p) => {
        sizes.push(a.numRows, b.numRows);
        return { dtrain: a, dtest: b, params: { ...p, maxDepth: 2 } };
      },
    });
    assert.deepEqual(sizes, [100, 100, 100, 100]);
    const own = train({ ...params, maxDepth: 2 }, dtrain.slice(folds[0]!.train), { numBoostRound: 2 });
    assert.equal(r.boosters[0]!.save('json'), own.booster.save('json'));
  });

  test('keeps query groups together', () => {
    const { x } = problem(60);
    const data = new DMatrix(x, { label: x.map((_, i) => i % 3), group: Array.from({ length: 12 }, () => 5) });
    const seen: number[][] = [];
    cv({ objective: 'rank:ndcg' }, data, {
      numBoostRound: 1,
      preprocess: (a, b, p) => (seen.push([...b.group!]), { dtrain: a, dtest: b, params: p }),
    });
    assert.deepEqual(seen, [[5, 5, 5, 5], [5, 5, 5, 5], [5, 5, 5, 5]]);
  });

  test('explains mistakes', () => {
    assert.throws(() => cv(params, dtrain, { nfold: 1 }), failure('ERR_INVALID_PARAMETER', /`nfold`/));
    assert.throws(() => cv(params, dtrain, { nfold: 500 }), failure('ERR_INVALID_DATA', /at least as many rows/));
    assert.throws(() => cv(params, matrix(), { stratified: true }), failure('ERR_INVALID_DATA', /class numbers/));
    assert.throws(() => cv(params, dtrain, { folds: 3 } as unknown as CvOptions), failure('ERR_INVALID_DATA', /`folds`/));
    assert.throws(() => cv(params, dtrain, { nfolds: 3 } as CvOptions), failure('ERR_INVALID_PARAMETER', /`nfold`/));
  });
});

describe('asynchronous training', () => {
  test('gives the same results', async () => {
    const options = { numBoostRound: 10, evals: { valid: dvalid } };
    const a = await trainAsync(params, dtrain, options);
    const b = train(params, dtrain, options);
    assert.equal(a.booster.save('json'), b.booster.save('json'));
    assert.deepEqual(a.history, b.history);
    assert.deepEqual((await cvAsync(params, dtrain)).test, cv(params, dtrain).test);
  });

  test('lets other work run and stops on request', async () => {
    const data = matrix('label', 4000);
    let ticks = 0;
    const timer = setInterval(() => ++ticks, 1);
    const stop = new AbortController();
    const running = trainAsync(params, data, {
      numBoostRound: 100000,
      signal: stop.signal,
      callbacks: [{ afterRound: () => void (ticks > 2 && stop.abort(new Error('enough'))) }],
    });
    await assert.rejects(running, /enough/).finally(() => clearInterval(timer));
    await assert.rejects(trainAsync(params, data, { signal: AbortSignal.abort() }), { name: 'AbortError' });
    await assert.rejects(cvAsync(params, data, { signal: AbortSignal.abort() }), { name: 'AbortError' });
  });
});
