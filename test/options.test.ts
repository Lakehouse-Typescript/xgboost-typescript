import assert from 'node:assert/strict';
import { after, before, describe, test } from 'node:test';
import {
  Booster,
  checkpoint,
  cv,
  DMatrix,
  earlyStopping,
  fromPythonParams,
  learningRateSchedule,
  logEvaluation,
  setWarningHandler,
  train,
  trainAsync,
  XGBClassifier,
  XGBoostError,
  XGBRanker,
  XGBRegressor,
  type Callback,
  type WarningHandler,
} from '../src/index.ts';
import { problem } from './support/data.ts';

/** Values of every kind. */
const VALUES: Readonly<Record<string, unknown>> = {
  text: 'ab',
  5: 5,
  '-1.5': -1.5,
  NaN,
  '{}': {},
  '[1]': [1],
  "['a']": ['a'],
  '[null]': [null],
  true: true,
  function: () => 1,
  Map: new Map([['a', 1]]),
  null: null,
  Date: new Date(0),
  bigint: 5n,
  symbol: Symbol('s'),
};

// Options are handed over as plain objects here, like from JavaScript.
type Any = any;
const { x, y, label } = problem(24);
const relevance = y.map((_, i) => i % 3);
const queries = { qid: y.map((_, i) => i >> 2) };
const data = (o: Any = {}): DMatrix => new DMatrix(x, { label: y, ...o });
const callback = (c: Callback): unknown => train({}, data(), { numBoostRound: 3, evals: { v: data() }, callbacks: [c] });

/** Name of an option or argument, the values it takes, and the call that uses it. */
type Case = [name: string, takes: string, run: (value: Any) => unknown];

/** Cases of a function with options. `takes` maps each option to its values. */
const options = (where: string, takes: Record<string, string>, run: (o: Any) => unknown): Case[] =>
  Object.entries(takes).map(([name, values]) => [`${where}.${name}`, values, (v) => run({ [name]: v })]);

const LOOP = {
  numBoostRound: '5 null',
  earlyStoppingRounds: '5 null',
  maximize: 'true null',
  customObjective: 'null',
  customMetrics: '{} null',
  callbacks: 'null',
  verboseEval: '5 true null',
};
const INFO = { weight: 'null', baseMargin: 'null', group: 'null', qid: 'null', labelLowerBound: 'null', labelUpperBound: 'null', featureWeights: 'null' };
const READ = { iterationRange: 'null', strictShape: 'true null', baseMargin: 'null', missing: '5 -1.5 NaN null', unknownCategories: 'null' };
const model = {
  missing: '5 -1.5 NaN null',
  unknownCategories: 'null',
  featureNames: 'null',
  featureTypes: 'null',
  featureWeights: 'null',
  importanceType: 'null',
  nEstimators: '5 null',
  earlyStoppingRounds: '5 null',
  maximize: 'true null',
  customObjective: 'null',
  customMetrics: '{} null',
  callbacks: 'null',
  objective: 'null',
  evalMetric: 'null',
  maxDepth: '5 bigint null',
  booster: 'null',
  interactionConstraints: 'null',
  treeMethod: 'null',
};

function cases(): Case[] {
  const { booster } = train({}, data(), { numBoostRound: 3 });
  const estimators = [
    [XGBRegressor, y, {}],
    [XGBClassifier, label, {}],
    [XGBRanker, relevance, queries],
  ].flatMap(([M, labels, q]: Any): Case[] => {
    const make = (p: Any = {}): Any => new M({ nEstimators: 2, ...p });
    const trained = make().fit(x, labels, q);
    const { name } = M;
    const evalSet = (e: Any): Any => ({ ...q, evalSet: [e] });
    const needed = M === XGBRanker ? '' : 'null';
    return [
      [name, '{}', (v) => new M(v)],
      ...options(name, model, (o) => {
        const m = make(o).fit(x, labels, evalSet({ x, y: labels, ...q }));
        return [m.predict(x), m.featureImportances];
      }),
      [`${name}.setParams`, '{}', (v) => make().setParams(v)],
      [`${name}.fit x`, '', (v) => make().fit(v, labels, q)],
      [`${name}.fit y`, '', (v) => make().fit(x, v, q)],
      [`${name}.fit options`, needed && '{}', (v) => make().fit(x, labels, v)],
      ...options(`${name}.fit`, { sampleWeight: 'null', baseMargin: 'null', evalSet: 'null', verbose: '5 true null', xgbModel: 'null', group: 'null', qid: needed }, (o) =>
        make().fit(x, labels, { ...q, ...o }),
      ),
      [`${name}.fit evalSet entry`, '', (v) => make().fit(x, labels, evalSet(v))],
      ...options(`${name}.fit evalSet entry`, { x: '', y: '', sampleWeight: 'null', baseMargin: 'null', group: 'null', qid: needed }, (o) =>
        make().fit(x, labels, evalSet({ x, y: labels, ...q, ...o })),
      ),
      [`${name}.load`, '', (v) => M.load(v)],
      [`${name}.load params`, '{}', (v) => M.load(trained.save(), v)],
      [`${name}.save`, '', (v) => trained.save(v)],
      [`${name}.predict x`, '', (v) => trained.predict(v)],
      [`${name}.score y`, '', (v) => trained.score(x, v, M === XGBRanker ? q : undefined)],
      [`${name}.score third`, needed, (v) => trained.score(x, labels, v)],
      ...['predict', 'predictMargin', 'predictContributions', 'predictInteractions', 'apply'].flatMap((method): Case[] => [
        [`${name}.${method} options`, '{}', (v) => trained[method](x, v)],
        ...options(`${name}.${method}`, { baseMargin: 'null', iterationRange: 'null' }, (o) => trained[method](x, o)),
      ]),
    ];
  });
  return [
    ['DMatrix', '', (v) => new DMatrix(v)],
    ['DMatrix options', '{}', (v) => new DMatrix(x, v)],
    ...options('DMatrix', { ...INFO, label: 'null', missing: '5 -1.5 NaN null', featureNames: 'null', featureTypes: 'null', unknownCategories: 'null' }, (o) => data(o)),
    ...options('DMatrix.set', { ...INFO, label: 'null' }, (o) => data().set(o)),
    ['DMatrix.slice', '[1]', (v) => data().slice(v)],
    ['DMatrix.setFeatureNames', 'null', (v) => data().setFeatureNames(v)],
    ['row', '', (v) => new DMatrix([[1, 2], v])],
    ['record', '{}', (v) => new DMatrix([{ a: 1 }, v])],
    ['columns', '{}', (v) => new DMatrix({ columns: v })],
    ['column', "[1] ['a'] [null]", (v) => new DMatrix({ columns: { a: v } })],
    ['featureNames of columns', "['a'] null", (v) => new DMatrix({ columns: { a: [1], b: [2] } }, { featureNames: v })],
    ['featureTypes of columns', '{} null', (v) => new DMatrix({ columns: { a: [1], b: [2] } }, { featureTypes: v })],
    ...options('dense', { data: '', shape: '' }, (o) => new DMatrix({ data: [1, 2], shape: [1, 2], ...o })),
    ...options('sparse', { data: '[1] [null]', indices: '[1]', indptr: '', shape: '', format: '' }, (o) =>
      new DMatrix({ format: 'csr', data: [1], indices: [0], indptr: [0, 1], shape: [1, 2], ...o }),
    ),
    ...options('Arrow table', { schema: '', getChildAt: '', numRows: '5' }, (o) =>
      new DMatrix({ numRows: 1, schema: { fields: [{ name: 'a' }] }, getChildAt: () => ({ get: () => 1 }), ...o }),
    ),
    ['Arrow column', 'Map', (v) => new DMatrix({ numRows: 1, schema: { fields: [{ name: 'a' }] }, getChildAt: () => v })],

    ['train params', '{}', (v) => train(v, data(), { numBoostRound: 1 })],
    ['train data', '', (v) => train({}, v)],
    ['train options', '{}', (v) => train({}, data(), v)],
    ...options('train', { ...LOOP, evals: '{} null', xgbModel: 'null' }, (o) => train({}, data(), { numBoostRound: 2, ...(o.earlyStoppingRounds && { evals: { v: data() } }), ...o })),
    ['evals entry', '', (v) => train({}, data(), { evals: { v } })],
    ['custom metric', 'function', (v) => booster.evaluate(data(), { v })],
    ['custom score', '5 -1.5 NaN', (v) => booster.evaluate(data(), { v: () => v })],
    ['custom gradient', '', (v) => train({}, data(), { customObjective: () => v })],
    ['cv params', '{}', (v) => cv(v, data(), { numBoostRound: 1 })],
    ['cv data', '', (v) => cv({}, v)],
    ['cv options', '{}', (v) => cv({}, data(), v)],
    ...options('cv', { ...LOOP, nfold: '5 null', stratified: 'null', folds: 'null', metrics: 'null', seed: '5 null', shuffle: 'true null', showStdv: 'true null' }, (o) =>
      cv({}, data(), { numBoostRound: 1, ...o }),
    ),
    ['cv.preprocess', 'null', (v) => cv({}, data(), { numBoostRound: 1, preprocess: typeof v === 'function' ? 5 : v })],
    ['cv fold', '', (v) => cv({}, data(), { folds: [v] })],

    ['Booster', '{}', (v) => new Booster(v)],
    ['Booster.load', '', (v) => Booster.load(v)],
    ['Booster.loadConfig', '', (v) => booster.copy().loadConfig(v)],
    ...(['featureNames', 'featureTypes'] as const).map((name): Case => [`Booster.${name}`, 'null', (v) => (booster.copy()[name] = v)]),
    ['Booster.bestIteration', '5 null', (v) => (booster.copy().bestIteration = v)],
    ['Booster.bestScore', '5 -1.5 NaN null', (v) => (booster.copy().bestScore = v)],
    ['Booster.update data', '', (v) => booster.copy().update(v)],
    ['Booster.update iteration', '5', (v) => booster.copy().update(data(), v)],
    ['Booster.update objective', 'null', (v) => booster.copy().update(data(), 3, v)],
    ['Booster.boost gradient', '', (v) => booster.copy().boost(data(), v)],
    ['Booster.evaluate metrics', '{} null', (v) => booster.evaluate(data(), v)],
    ['Booster.evaluate margin', 'true null', (v) => booster.evaluate(data(), {}, v)],
    ...options('Booster.predict', { ...READ, outputMargin: 'true null', training: 'true null' }, (o) => booster.predict(x, o)),
    ...options('Booster.predictLeaf', READ, (o) => booster.predictLeaf(x, o)),
    ...options('Booster.predictContributions', { ...READ, approximate: 'true null' }, (o) => booster.predictContributions(x, o)),
    ...options('Booster.predictInteractions', READ, (o) => booster.predictInteractions(x, o)),
    ['iterationRange begin', '', (v) => booster.predict(x, { iterationRange: [v, 2] })],
    ['Booster.featureImportance', '', (v) => booster.featureImportance(v)],
    ...options('Booster.dump', { format: 'null', withStats: 'true null', style: '{} null' }, (o) => booster.dump(o)),
    ...options('style', { yesColor: 'text null', noColor: 'text null', rankdir: 'text null', conditionNode: '{} null', leafNode: '{} null', graph: '{} null' }, (style) =>
      booster.dump({ format: 'dot', style }),
    ),
    ['Booster.slice', '', (v) => booster.slice(v, 2)],
    ['Booster.save', '', (v) => booster.save(v)],

    ['earlyStopping', '', (v) => earlyStopping(v)],
    ...options('earlyStopping', { rounds: '5', metric: 'null', data: 'null', maximize: 'true null', saveBest: 'true null', minDelta: '5 null' }, (o) =>
      callback(earlyStopping({ rounds: 1, ...o })),
    ),
    ['learningRateSchedule', '', (v) => callback(learningRateSchedule(typeof v === 'function' ? 5 : v))],
    ['learningRateSchedule result', '5', (v) => callback(learningRateSchedule(() => v))],
    ...options('logEvaluation', { period: '5 null', showStdv: 'true null', logger: 'function' }, (o) => callback(logEvaluation({ logger: () => {}, ...o, ...(o.logger === null && { logger: 5 }) }))),
    ['checkpoint interval', '5', (v) => callback(checkpoint(v, () => {}))],
    ['checkpoint save', 'function', (v) => callback(checkpoint(1, v))],
    ['callback', '', (v) => callback(v)],
    ...estimators,
  ];
}

describe('values of the wrong kind', () => {
  let previous: WarningHandler | null;
  const { log } = console;
  before(() => {
    previous = setWarningHandler(null);
    console.log = () => {};
  });
  after(() => {
    setWarningHandler(previous);
    console.log = log;
  });

  test('give an error of the library everywhere', () => {
    const found: string[] = [];
    let calls = 0;
    for (const [name, takes, run] of cases()) {
      const good = new Set(takes === '' ? [] : takes.split(' '));
      for (const [kind, value] of Object.entries(VALUES)) {
        ++calls;
        let outcome = 'accepted';
        try {
          run(value);
        } catch (e) {
          outcome = e instanceof XGBoostError ? 'refused' : String(e);
        }
        if (outcome !== (good.has(kind) ? 'accepted' : 'refused')) found.push(`${name} = ${kind}: ${outcome}`);
      }
    }
    assert.deepEqual(found, []);
    assert.ok(calls > 4000);
  });

  test('are refused as abort signals and warning handlers', async () => {
    for (const [kind, signal] of Object.entries(VALUES)) {
      if (kind !== 'null') await assert.rejects(trainAsync({}, data(), { signal } as Any), XGBoostError, kind);
      if (kind !== 'null' && kind !== 'function') assert.throws(() => setWarningHandler(signal as Any), XGBoostError, kind);
    }
  });
});

test('`null` stands for the default', () => {
  const same = (run: (o: Any) => unknown, names: readonly string[]): void => {
    const wanted = JSON.stringify(run({}));
    for (const name of names) assert.equal(JSON.stringify(run({ [name]: null })), wanted, name);
  };
  const d = new DMatrix(x, { label });
  const params = { objective: 'binary:logistic' } as const;
  const lowest = (p: Float32Array): number => p.reduce((a, b) => Math.min(a, b));
  same((o) => {
    const { booster, history } = train(params, d, { evals: { d }, customMetrics: { lowest }, ...o });
    return [booster.numBoostedRounds, history];
  }, Object.keys(LOOP).filter((name) => name !== 'customMetrics'));
  same((o) => cv(params, d, { numBoostRound: 2, ...o }).test, ['nfold', 'stratified', 'folds', 'metrics', 'seed', 'shuffle', 'preprocess', 'showStdv']);
  same((o) => {
    const lines: string[] = [];
    cv(params, d, { numBoostRound: 3, callbacks: [logEvaluation({ logger: (line) => lines.push(line), ...o })] });
    return lines;
  }, ['period', 'showStdv']);
  same((o) => {
    const m = new XGBClassifier({ nEstimators: 3, ...o });
    return [m.params, [...m.fit(x, label).predictProba(x)]];
  }, Object.keys(model).filter((name) => name !== 'nEstimators'));
  const defaults = { numBoostRound: 3, customMetrics: null };
  assert.equal(train({}, d, Object.create(defaults, { verboseEval: { value: false, enumerable: true } }) as Any).booster.numBoostedRounds, 3);
  const m = new XGBRegressor({ nEstimators: 2, maxDepth: 1 }).setParams({ maxDepth: null } as Any);
  assert.deepEqual([m.params.nEstimators, 'maxDepth' in m.params], [2, false]);
});

test('options can come from a prototype or from getters', async () => {
  const d = new DMatrix(x, { label });
  const params = { objective: 'binary:logistic' } as const;
  /** The same options as own values, from a prototype, from getters and hidden from loops. */
  const forms = (o: Any): Any[] => {
    const [first, ...more] = Object.entries(o);
    const own = Object.fromEntries([first!]);
    const rest = Object.fromEntries(more);
    class Settings {
      constructor() {
        Object.assign(this, own);
      }
    }
    for (const [name, value] of more) Object.defineProperty(Settings.prototype, name, { get: () => value, configurable: true });
    const hidden = Object.defineProperties({ ...own }, Object.fromEntries(more.map(([name, value]) => [name, { value }])));
    return [o, Object.assign(Object.create(rest), own), new Settings(), hidden];
  };
  const same = (o: Any, run: (o: Any) => unknown): void => {
    const [wanted, ...others] = forms(o).map((form) => JSON.stringify(run(form)));
    assert.notEqual(wanted, JSON.stringify(run({ [Object.keys(o)[0]!]: Object.values(o)[0] })), 'the options have an effect');
    for (const other of others) assert.equal(other, wanted);
  };
  const qid = x.map((_, i) => i >> 2);
  const { booster } = train(params, d, { numBoostRound: 6 });
  same({ evals: { d }, numBoostRound: 3 }, (o) => train(params, d, o).history);
  same({ numBoostRound: 2, nfold: 4, seed: 9 }, (o) => cv(params, d, o));
  same({ outputMargin: true, iterationRange: [0, 2] }, (o) => [...booster.predict(x, o)]);
  same({ withStats: true, format: 'json' }, (o) => booster.dump(o));
  same({ maxDepth: 1, eta: 0.9 }, (o) => train(o, d, { numBoostRound: 2 }).booster.dump());
  same({ nEstimators: 2, maxDepth: 1 }, (o) => new XGBRegressor(o).fit(x, label).booster.dump());
  same({ verbose: false, sampleWeight: x.map((_, i) => i % 3) }, (o) => new XGBRegressor({ nEstimators: 2 }).fit(x, label, o).booster.dump());
  same({ maxDepth: 2, evalMetric: ['error', 'auc'] }, (o) => train(o, d, { numBoostRound: 2, evals: { d } }).history);
  same({ maxDepth: 2, evalMetric: ['error', 'auc'] }, (o) => cv(o, d, { numBoostRound: 2 }));
  same({ nEstimators: 2, maxDepth: 1 }, (o) => new XGBRegressor().setParams(o).fit(x, label).booster.dump());
  assert.throws(() => train({}, d, Object.assign(Object.create({ rounds: 3 }), { numBoostRound: 1 })), { name: 'XGBoostError', message: /no option `rounds`/ });
  for (const o of forms({ max_depth: 3, eta: 0.5, n_estimators: 7 })) assert.deepEqual(fromPythonParams(o), { maxDepth: 3, eta: 0.5, nEstimators: 7 });
  for (const [Model, objective] of [[XGBRegressor, 'reg:squarederror'], [XGBClassifier, 'binary:logistic'], [XGBRanker, 'rank:ndcg']] as const) {
    const saved = train({ objective }, new DMatrix(x, { label, qid }), { numBoostRound: 2 }).booster.save();
    for (const o of forms({ missing: -1, seed: 7, eta: 0.01 })) {
      const m = Model.load(saved, o);
      const config = JSON.parse(m.booster.saveConfig()).learner;
      assert.deepEqual([m.params.missing, m.params.seed, m.params.eta], [-1, 7, 0.01]);
      assert.equal(config.generic_param.seed, '7');
      assert.match(JSON.stringify(config.gradient_booster), /"eta":"0\.00999/);
    }
  }
  for (const o of forms({ verboseEval: false, signal: AbortSignal.abort() })) {
    await assert.rejects(trainAsync(params, d, o), { name: 'AbortError' });
  }
  for (const o of forms({ verbose: false, qid })) new XGBRanker({ nEstimators: 1 }).fit(x, label, o);
});

test('methods are no options', () => {
  const d = new DMatrix(x, { label });
  // What compilers make of a class for old engines.
  const Settings = function (this: Any): void {
    this.numBoostRound = 3;
  } as Any;
  Settings.prototype = { constructor: Settings, describe: () => '' };
  assert.equal(train({}, d, new Settings()).booster.numBoostedRounds, 3);
  const polluted = Object.prototype as Any;
  polluted.extend = () => 1;
  try {
    assert.equal(new XGBRegressor({ nEstimators: 1 }).fit(x, label, { verbose: false }).booster.numBoostedRounds, 1);
  } finally {
    delete polluted.extend;
  }
  // Functions of your own stay options.
  const lines: string[] = [];
  const logger = (line: string): void => void lines.push(line);
  train({}, d, { numBoostRound: 1, evals: { d }, callbacks: [logEvaluation(Object.assign(Object.create({ logger }), { period: 1 }))] });
  assert.equal(lines.length, 1);
  assert.throws(() => train({}, d, { numBoostRound: 1, extend: () => 1 } as Any), { name: 'XGBoostError', message: /no option `extend`/ });
});

test('constraints of another kind are refused', () => {
  const plain = new DMatrix(x, { label });
  const named = new DMatrix(x, { label, featureNames: x[0]!.map((_, i) => `f${i}`) });
  const trees = (d: DMatrix, monotoneConstraints: Any): unknown => train({ monotoneConstraints }, d, { numBoostRound: 2 }).booster.dump();
  const list = x[0]!.map((_, i) => (i === 0 ? 1 : -1));
  for (const d of [plain, named]) {
    assert.deepEqual(trees(d, Int8Array.from(list)), trees(d, list));
    assert.deepEqual(trees(d, Float64Array.from(list)), trees(d, list));
    for (const wrong of [new Map([['f0', 1]]), new Set([1]), new Date(0), new DataView(new ArrayBuffer(8))]) {
      assert.throws(() => trees(d, wrong), { name: 'XGBoostError', message: /`monotoneConstraints` is a list or an object with names of features such as `\{ age: 1 \}`, received a (Map|Set|Date|DataView) without/ });
    }
  }
  assert.throws(() => train({ interactionConstraints: [new DataView(new ArrayBuffer(8))] } as Any, plain), { name: 'XGBoostError', message: /is a list of groups/ });
});

test('columns can have the names of object methods', () => {
  const names = ['constructor', 'toString', '__proto__', 'grid'];
  const rows = x.map((r) => Object.defineProperty({ constructor: r[0], toString: r[1], grid: r[0]! * r[1]! }, '__proto__', { value: r[2], enumerable: true })) as Any[];
  const featureNames = Object.keys(rows[0]!);
  assert.deepEqual([...featureNames].sort(), [...names].sort());
  const matrix = x.map((_, i) => featureNames.map((n) => Object.getOwnPropertyDescriptor(rows[i], n)!.value as number));
  const trees = (data: Any, monotoneConstraints: Any): unknown => {
    const m = new XGBRegressor({ nEstimators: 3, monotoneConstraints }).fit(data, label);
    return JSON.parse(m.booster.save('json')).learner.gradient_booster.model.trees;
  };
  const list = (one: string): number[] => featureNames.map((n) => (n === one ? 1 : 0));
  assert.deepEqual(trees(rows, { grid: 1 }), trees(matrix, list('grid')));
  assert.deepEqual(trees(rows, { constructor: 1 }), trees(matrix, list('constructor')));
  assert.deepEqual(trees(rows, JSON.parse('{ "__proto__": 1 }')), trees(matrix, list('__proto__')));
  assert.deepEqual(trees(rows, {}), trees(matrix, list('')));
});

test('without an objective estimators have their usual one', () => {
  for (const objective of [null, undefined]) {
    const reset = { objective } as Any;
    for (const [Model, usual] of [[XGBRegressor, 'reg:squarederror'], [XGBClassifier, 'binary:logistic'], [XGBRanker, 'rank:ndcg']] as const) {
      assert.equal(new Model(reset).params.objective, usual);
      assert.equal(new Model({}).setParams(reset).params.objective, usual);
    }
    const m = new XGBClassifier({ nEstimators: 3 }).setParams(reset).fit(x, label);
    assert.equal(m.booster.objective, 'binary:logistic');
    assert.deepEqual([...XGBClassifier.load(m.save()).predictProba(x)], [...m.predictProba(x)]);
    // Three classes and back to two.
    m.fit(x, x.map((_, i) => i % 3));
    assert.equal(m.booster.objective, 'multi:softprob');
    assert.equal(m.setParams(reset).fit(x, label).booster.objective, 'binary:logistic');
    // One spelling resets the other.
    const rate = new XGBRegressor({ learningRate: 0.1 }).setParams({ eta: objective } as Any);
    assert.deepEqual([rate.params.learningRate, rate.params.eta ?? undefined], [undefined, undefined]);
    assert.equal(new XGBRegressor({ eta: 0.1 }).setParams({ learningRate: objective } as Any).params.eta, undefined);
  }
});

test('messages show what they received', () => {
  const d = new DMatrix(x, { label });
  const wrong = (run: () => unknown, message: RegExp): void => assert.throws(run, { name: 'XGBoostError', message });
  wrong(() => checkpoint(undefined as Any, () => {}), /number of rounds between two calls first, received undefined/);
  wrong(() => checkpoint(null as Any, () => {}), /received null/);
  wrong(() => train({ maxDepth: [3] } as Any, d), /`maxDepth` expects a number, received \[3\]/);
  wrong(() => train({ maxDepth: Int32Array.of(3, 4) } as Any, d), /`maxDepth` expects a number, received \[3,4\]/);
  wrong(() => train({ interactionConstraints: new Set() } as Any, d), /`interactionConstraints` is a list of groups/);
  wrong(() => train({}, d, { evals: Object.create({ d }) }), /received an object without properties of its own/);
  wrong(() => train({}, d, { evals: new Map([['d', d]]) } as Any), /received a Map/);
  wrong(() => cv({}, d, { evalsResult: {} } as Any), /that of `cv` as `train` and `test`/);
  for (const seed of [-1, 1.5, 2 ** 32]) wrong(() => cv({}, d, { seed }), /`seed` of `cv` is a whole number from 0 to 4294967295/);
  const m = new XGBRegressor({ nEstimators: 1 }).fit(x, label);
  assert.equal(m.score(x, label, BigInt64Array.from(x, () => 2n) as Any), m.score(x, label));
  assert.equal(m.score(x, label, x.map(() => true) as Any), m.score(x, label));
  wrong(() => m.score(x, label, 5 as Any), /`sampleWeight` must be an array, received number/);
  wrong(() => m.score(x, label, x.map(() => 0)), /`sampleWeight` needs a weight above 0/);
  // Only the ratios of the weights matter.
  const large = new XGBRegressor({ nEstimators: 1 }).fit(x, label.map((v) => v * 1e10 + 1));
  const wide = label.map((v) => v * 1e10 + 1);
  for (const size of [2 ** -1070, 1e-300, 3, 2 ** 40, 1e300, 1.5e308]) {
    for (const [model, y] of [[m, label], [large, wide]] as const) {
      const gap = Math.abs(model.score(x, y, x.map(() => size)) - model.score(x, y));
      assert.ok(gap <= (size === 2 ** 40 || size === 2 ** -1070 ? 0 : 1e-12), `${size}: ${gap}`);
    }
  }
  let reads = 0;
  const counted = Object.defineProperty({}, 'missing', { enumerable: true, get: () => (++reads, -1) }) as Any;
  XGBRegressor.load(m.save(), counted);
  assert.equal(reads, 1);
  for (const estimator of [m, new XGBRegressor()] as Any[]) {
    for (const run of [
      () => new XGBRegressor(estimator),
      () => new XGBRegressor().setParams(estimator),
      () => XGBClassifier.load('{}', estimator),
      () => train(estimator, d),
      () => cv(estimator, d),
      () => fromPythonParams(estimator),
    ]) wrong(run, /For an estimator these are its `params`/);
  }
  wrong(() => train({}, d, new (class {})() as Any), /received an object without properties of its own/);
  wrong(() => train({}, d, Object.create(Object.create(Object.create(null)))), /received an object without properties of its own/);
  wrong(() => train({}, d, Object.create({ constructor: null })), /received an object without properties of its own/);
  wrong(() => m.score(x, label, x.map(() => -1)), /`sampleWeight` holds numbers of at least 0, received -1/);
});
