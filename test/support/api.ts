/** Replays the programs of `reference/api.py` with the public API. */
import {
  Booster,
  cv,
  DMatrix,
  earlyStopping,
  fromPythonParams,
  learningRateSchedule,
  logEvaluation,
  train,
  XGBClassifier,
  XGBRanker,
  XGBRegressor,
  type Callback,
  type CustomObjective,
  type EvalHistory,
  type ImportanceType,
  type LabelInput,
  type MatrixInput,
  type MetaInfo,
  type Params,
  type Prediction,
  type ClassifierParams,
  type RankerParams,
} from '../../src/index.ts';
import { Differences, toNumber } from './text.ts';

type Types = Record<string, 'c'> | undefined;

const f32 = Math.fround;

/** The loss `|r| - log(1 + |r|)`. */
const customObjective: CustomObjective = (margin, data) => {
  const residual = Array.from(margin, (m, i) => m - data.label![i]!);
  return {
    grad: residual.map((r) => r / (1 + Math.abs(r))),
    hess: residual.map((r) => {
      const h = 1 / (1 + Math.abs(r));
      return h * h;
    }),
  };
};

/** The recorded columns in the layout of the case. */
function layOut(c: any, raw: Record<string, any[]>): MatrixInput {
  const names = Object.keys(raw);
  if (c.layout === 'frame') {
    const columns: Record<string, ArrayLike<any>> = {};
    for (const name of names) columns[name] = c.kinds[name] === 'int' ? Int32Array.from(raw[name]!) : raw[name]!;
    return { columns };
  }
  const rows = raw[names[0]!]!.length;
  const shape = [rows, names.length] as const;
  const value = (r: number, col: number): number | null => raw[names[col]!]![r];
  if (c.layout === 'dense') return Array.from({ length: rows }, (_, r) => names.map((_, col) => value(r, col)));
  const byRow = c.layout === 'csr';
  const indptr = [0];
  const indices: number[] = [];
  const data: number[] = [];
  for (let a = 0; a < shape[byRow ? 0 : 1]; ++a) {
    for (let b = 0; b < shape[byRow ? 1 : 0]; ++b) {
      const v = byRow ? value(a, b) : value(b, a);
      if (v === null) continue;
      indices.push(b);
      data.push(v);
    }
    indptr.push(indices.length);
  }
  return { format: c.layout, indptr, indices, data, shape };
}

function labels(c: any, y: (number | string)[]): LabelInput {
  const values = y.map(toNumber);
  return c.targets === 1 ? values : { data: values, shape: [values.length / c.targets, c.targets] };
}

const metaInfo = (info: any): MetaInfo => ({ weight: info.weight, qid: info.qid, baseMargin: info.base_margin });

function compareTensor(out: Differences, what: string, got: Prediction, want: any): void {
  out.json(`${what} shape`, got.shape, want.shape);
  out.numbers(what, got, want.data.map((v: number | string) => f32(toNumber(v))));
}

function compareModel(out: Differences, what: string, got: Booster, want: any): void {
  // Linear models keep the parameters that the reference forgets when an attribute is stored.
  const comparable = want.config && got.type !== 'gblinear';
  out.text(what, got.save('json'), want.json);
  out.json(`${what} attributes`, [...got.attributes].sort(), Object.entries(want.attributes).sort());
  out.json(`${what} rounds`, got.numBoostedRounds, want.rounds);
  if (comparable) out.text(`${what} config`, got.saveConfig(), want.config);
  out.text(`${what} after a round trip`, Booster.load(got.save()).save('json'), want.json);
}

function compareHistory(out: Differences, got: EvalHistory, want: Record<string, Record<string, any[]>>): void {
  const keys = (h: object) => Object.entries(h).map(([name, metrics]) => [name, Object.keys(metrics)]);
  out.json('history', keys(got), keys(want));
  for (const [name, metrics] of Object.entries(want)) {
    for (const [metric, scores] of Object.entries(metrics)) {
      out.numbers(`history of ${name} ${metric}`, got[name]?.[metric] ?? [], scores.map(toNumber));
    }
  }
}

function sorted(scores: Record<string, any>): [string, number | number[]][] {
  const round = (v: any) => (Array.isArray(v) ? v.map((x) => f32(toNumber(x))) : f32(toNumber(v)));
  return Object.keys(scores).sort().map((k) => [k, round(scores[k])]);
}

function compareTrain(out: Differences, c: any, params: Params, types: Types): void {
  const want = c.out;
  const xv = layOut(c, c.xv);
  const dtrain = new DMatrix(layOut(c, c.x), { label: labels(c, c.y), featureTypes: types, ...metaInfo(c.info) });
  const valid = () => new DMatrix(xv, { label: labels(c, c.yv), featureTypes: types, ...metaInfo(c.infov) });
  const dvalid = valid();
  const lines: string[] = [];
  const callbacks: Callback[] = [logEvaluation({ period: 3, logger: (line) => lines.push(line) })];
  if (c.learningRates) callbacks.push(learningRateSchedule(c.learningRates));
  if (c.stop) {
    const maximize = c.customMetric ? false : undefined;
    callbacks.push(earlyStopping({ rounds: c.stop, saveBest: c.saveBest, minDelta: c.minDelta, maximize }));
  }
  const { booster: b, history } = train(params, dtrain, {
    numBoostRound: c.rounds,
    evals: { train: dtrain, valid: dvalid },
    callbacks,
    customObjective: c.customObjective ? customObjective : undefined,
    customMetrics: c.customMetric ? { largest: (margin) => margin.reduce((a, v) => Math.max(a, v), -Infinity) } : undefined,
  });
  compareHistory(out, history, want.history);
  compareModel(out, 'model', b, want.model);
  out.json('lines', lines, want.lines);
  compareTensor(out, 'value', b.predict(dvalid), want.value);
  compareTensor(out, 'margin', b.predict(dvalid, { outputMargin: true }), want.margin);
  compareTensor(out, 'contributions', b.predictContributions(dvalid), want.contributions);
  if (want.leaf) compareTensor(out, 'leaf', b.predictLeaf(dvalid), want.leaf);
  if (want.interactions) compareTensor(out, 'interactions', b.predictInteractions(dvalid), want.interactions);
  compareTensor(out, 'value of raw data', b.predict(xv, { baseMargin: c.infov.base_margin }), want.value);
  out.json('dump', b.dump({ withStats: true }), want.dump);
  for (const [kind, scores] of Object.entries<any>(want.scores)) {
    // Those of linear models with several outputs are part of `coefficients`.
    if (Object.values(scores).some((v) => Array.isArray(v) && b.type === 'gblinear')) continue;
    out.json(`${kind} scores`, sorted(b.featureImportance(kind as ImportanceType)), sorted(scores));
  }
  if (want.table) compareTable(out, b, want.table);
  if (want.continued) {
    // A parameter has only one of its names.
    const { eta: _, ...others } = params;
    const more = train({ ...others, learningRate: 0.2 }, valid(), { numBoostRound: 3, xgbModel: b });
    // Python keeps the best round of the first training.
    more.booster.bestIteration = b.bestIteration;
    more.booster.bestScore = b.bestScore;
    compareModel(out, 'continued model', more.booster, want.continued);
  }
}

/** Python reads the numbers of the table from a text dump, they agree as 32-bit floats. */
function compareTable(out: Differences, b: Booster, want: any[][]): void {
  const float = (v: any) => (v === null ? null : String(f32(toNumber(v))));
  const table = b.treeTable();
  out.json('table size', table.length, want.length);
  table.forEach((row, i) => {
    const w = want[i];
    if (!w) return;
    out.json(
      `table row ${i}`,
      [
        row.tree, row.target, row.node, row.id, row.feature ?? 'Leaf', float(row.split), row.yes, row.no, row.missing,
        float(row.gain), float(row.cover), row.categories,
      ],
      [...w.slice(0, 5), float(w[5]), ...w.slice(6, 9), float(w[9]), float(w[10]), w[11]],
    );
  });
}

function compareCv(out: Differences, c: any, params: Params, types: Types): void {
  const lines: string[] = [];
  const result = cv(params, new DMatrix(layOut(c, c.x), { label: labels(c, c.y), featureTypes: types, ...metaInfo(c.info) }), {
    numBoostRound: c.rounds,
    nfold: c.nfold,
    stratified: c.stratified,
    earlyStoppingRounds: c.stop ?? undefined,
    seed: c.seed,
    shuffle: c.shuffle,
    callbacks: [logEvaluation({ period: 2, logger: (line) => lines.push(line) })],
  });
  const got: Record<string, readonly number[]> = {};
  for (const part of ['train', 'test'] as const) {
    for (const [metric, scores] of Object.entries(result[part])) {
      got[`${part}-${metric}-mean`] = scores.mean;
      got[`${part}-${metric}-std`] = scores.std;
    }
  }
  out.json('cv results', Object.keys(got).sort(), Object.keys(c.out.cv).sort());
  for (const [name, scores] of Object.entries<any[]>(c.out.cv)) out.numbers(`cv ${name}`, got[name] ?? [], scores.map(toNumber));
  out.json('lines', lines, c.out.lines);
}

function compareEstimator(out: Differences, c: any, params: Params, types: Types): void {
  const want = c.out;
  const family = c.params.objective.split(':')[0];
  const [ranking, classes] = [family === 'rank', family === 'binary' || family === 'multi'];
  const x = layOut(c, c.x);
  const xv = layOut(c, c.xv);
  const [y, yv] = [labels(c, c.y), labels(c, c.yv)];
  const { info, infov } = c;
  const ones = (n: number) => new Float32Array(n).fill(1);
  const options = { sampleWeight: info.weight, baseMargin: info.base_margin };
  const first = { x, y, ...options };
  const size = ranking ? new Set(infov.qid).size : c.yv.length / c.targets;
  const second = { x: xv, y: yv, sampleWeight: info.weight && ones(size), baseMargin: infov.base_margin };
  const p = { ...params, featureTypes: types };
  let m: XGBRanker | XGBClassifier<number> | XGBRegressor;
  if (ranking) {
    const evalSet = [{ ...first, qid: info.qid }, { ...second, qid: infov.qid }];
    m = new XGBRanker(p as RankerParams).fit(x, y as number[], { ...options, qid: info.qid, evalSet: evalSet as any });
  } else if (classes) {
    m = new XGBClassifier<number>(p as ClassifierParams).fit(x, y as number[], { ...options, evalSet: [first, second] as any });
  } else {
    m = new XGBRegressor(p).fit(x, y as number[], { ...options, evalSet: [first, second] as any });
  }
  compareModel(out, 'model', m.booster, want.model);
  compareHistory(out, m.evalsResult, want.history);
  const predicted = want.value.data.map((v: any) => (classes ? toNumber(v) : f32(toNumber(v))));
  const flat = (v: ArrayLike<number>) => (Array.isArray(v) ? v.flat() : v);
  out.numbers('value', flat(m.predict(xv) as ArrayLike<number>), predicted);
  // Python reads the numbers of linear models from their text form.
  const shown = (v: number): number => f32(m.booster.type === 'gblinear' ? Number(v.toPrecision(6)) : v);
  out.numbers('intercept', Array.from(m.intercept, shown), want.intercept.data.map((v: any) => f32(toNumber(v))));
  if (want.importances) out.numbers('importances', m.featureImportances, want.importances.data.map((v: any) => f32(toNumber(v))));
  if (want.leaf) compareTensor(out, 'leaf', m.apply(xv), want.leaf);
  if (want.coefficients) out.numbers('coefficients', Array.from(m.coefficients.weights, shown), want.coefficients.data.map((v: any) => f32(toNumber(v))));
  if (m instanceof XGBClassifier) compareProbabilities(out, c.params.objective, m.predictProba(xv), want.probabilities);
  if (want.score !== undefined) {
    const score = m instanceof XGBRanker ? m.score(xv, yv as number[], { qid: infov.qid }) : (m as XGBRegressor).score(xv, yv as number[]);
    const expected = toNumber(want.score);
    // scikit-learn sums in another order.
    if (Math.abs(score - expected) > 1e-6 * Math.max(1, Math.abs(expected))) out.numbers('score', [score], [expected]);
  }
  out.text('model file', m.save('json') as string, want.file);
  const loaded = (ranking ? XGBRanker : classes ? XGBClassifier : XGBRegressor).load(want.file, { featureTypes: types });
  out.numbers('value of the loaded model', flat(loaded.predict(xv) as ArrayLike<number>), predicted);
}

function compareProbabilities(out: Differences, objective: string, got: Prediction, want: any): void {
  if (objective !== 'multi:softmax' && objective !== 'binary:logitraw') {
    compareTensor(out, 'probabilities', got, want);
    return;
  }
  // Python derives these with SciPy, which rounds differently.
  want.data.forEach((v: any, i: number) => {
    if (Math.abs(got[i]! - toNumber(v)) > 3e-7) out.numbers(`probability ${i}`, [got[i]!], [toNumber(v)]);
  });
}

/** Replays a case and returns the differences. */
export function compareApi(c: any): string[] {
  const out = new Differences();
  const types: Record<string, 'c'> = {};
  for (const [name, kind] of Object.entries(c.kinds)) if (kind === 'code') types[name] = 'c';
  out.step(c.kind, () => {
    const params = fromPythonParams(c.params);
    const run = { train: compareTrain, cv: compareCv, estimator: compareEstimator }[c.kind as 'train' | 'cv' | 'estimator'];
    run(out, c, params, c.layout === 'frame' ? types : undefined);
  });
  return out.list;
}
