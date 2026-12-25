/** Replays the runs of `reference/core.py`, down to the bytes of models and dumps. */
import type { DumpFormat, ImportanceType } from '../../src/booster/booster.ts';
import { Dataset } from '../../src/data/dataset.ts';
import { countPresent, type FeatureMatrix } from '../../src/data/matrix.ts';
import { parseJson, parseUbjson, writeJson, writeUbjson } from '../../src/io/json.ts';
import { Learner } from '../../src/learner/learner.ts';
import { bytes, Differences, fixed17, floats } from './text.ts';

/** The recorded values of a data set, dense or sparse. */
export function matrix(c: any): FeatureMatrix {
  const { rows, cols } = c;
  const x = floats(c.x as string);
  if (!c.sparse) return { kind: 'dense', nRow: rows, nCol: cols, nnz: countPresent(x), values: x };
  const indptr = new Uint32Array(rows + 1);
  const indices: number[] = [];
  const values: number[] = [];
  for (let i = 0; i < rows; ++i) {
    for (let j = 0; j < cols; ++j) {
      const v = x[i * cols + j]!;
      if (Number.isNaN(v)) continue;
      indices.push(j);
      values.push(v);
    }
    indptr[i + 1] = indices.length;
  }
  return {
    kind: 'csr', nRow: rows, nCol: cols, nnz: values.length,
    indptr, indices: Uint32Array.from(indices), values: Float32Array.from(values),
  };
}

function dataset(c: any, types: string[], featureWeights: Float32Array | null): Dataset {
  const d = new Dataset(matrix(c));
  if (c.y) d.labels = { values: floats(c.y as string), cols: c.targets };
  // `DMatrix` checks this before the data gets here.
  if (d.labels?.values.some((v) => !Number.isFinite(v))) throw new Error('Labels must be finite.');
  d.weights = floats(c.weight);
  d.labelLowerBound = floats(c.lower);
  d.labelUpperBound = floats(c.upper);
  d.featureWeights = featureWeights;
  if (c.group) {
    const ptr = new Uint32Array(c.group.length + 1);
    c.group.forEach((size: number, i: number) => (ptr[i + 1] = ptr[i]! + size));
    d.groupPtr = ptr;
  }
  if (c.margin) {
    const values = floats(c.margin as string);
    d.baseMargin = { values, cols: values.length / c.rows };
  }
  if (types.includes('c')) d.isCat = Uint8Array.from(types, (t) => (t === 'c' ? 1 : 0));
  return d;
}

function args(pairs: [string, string][]): Map<string, string | string[]> {
  const out = new Map<string, string | string[]>();
  for (const [k, v] of pairs) {
    if (k === 'eval_metric') out.set(k, [...((out.get(k) as string[]) ?? []), v]);
    else out.set(k, v);
  }
  return out;
}

/** The library keeps gradients by output, recorded ones are by row. */
function gradients(rows: number, grad: Float32Array, hess: Float32Array) {
  const k = grad.length / rows;
  const data = new Float32Array(2 * grad.length);
  for (let i = 0; i < rows; ++i) {
    for (let t = 0; t < k; ++t) {
      data[2 * (t * rows + i)] = grad[i * k + t]!;
      data[2 * (t * rows + i) + 1] = hess[i * k + t]!;
    }
  }
  return { n: rows, k, data };
}

const text = (l: Learner): string => writeJson(l.saveModel());

export interface Outcome {
  differences: string[];
  /** Whether both sides agree on an error. */
  bothFailed: boolean;
}

/** Replays a case, on data that is made in another way if there is any. */
export function compareCore(c: any, made: { train?: () => Dataset; test?: () => Dataset } = {}): Outcome {
  const out = new Differences();
  const done = (bothFailed = false) => ({ differences: out.list, bothFailed });
  const l = new Learner();
  const params = args(c.params);
  const evals: string[] = [];
  let failure: Error | null = null;
  let train!: Dataset;
  let test!: Dataset;
  try {
    train = made.train?.() ?? dataset(c.train, c.types, floats(c.featureWeights));
    test = made.test?.() ?? dataset(c.test, c.types, null);
    l.featureNames = c.names ?? [];
    l.featureTypes = c.types;
    l.configure(params);
    for (let i = 0; i < c.rounds; ++i) {
      const change = c.changes?.[i] ?? {};
      if (change.params) l.configure(new Map(change.params));
      if (change.grad) l.boost(train, gradients(train.nRow, floats(change.grad as string), floats(change.hess as string)));
      else l.update(train, i);
      const line = (name: string, d: Dataset) =>
        l.evaluate(d).map((m) => `\t${name}-${m.metric}:${fixed17(m.value)}`).join('');
      evals.push(`[${i}]${line('train', train)}${line('test', test)}`);
    }
  } catch (e) {
    failure = e as Error;
  }
  if (c.error) {
    if (failure) return done(true);
    // An evaluation of the reference that overflows is an error there and a NaN here.
    if (!c.error.includes('Invalid output score')) out.list.push(`trained, the reference says: ${c.error}`);
    return done();
  }
  if (failure) {
    out.step('training', () => {
      throw failure;
    });
    return done();
  }
  compareModel(out, c, l, train, test, evals);
  return done();
}

/** Gives every NaN the same bits. JavaScript has only one, C++ keeps signs and payloads. */
function oneNaN(file: Uint8Array): Uint8Array {
  const out = file.slice();
  for (let i = 0; i + 3 < out.length; ++i) {
    if (!((out[i] === 127 || out[i] === 255) && (out[i + 1] === 192 || out[i + 1] === 224) && !out[i + 2] && !out[i + 3])) continue;
    out[i] = 127;
    out[i + 1] = 192;
  }
  return out;
}

function compareModel(
  out: Differences, c: any, l: Learner, train: Dataset, test: Dataset, evals: string[],
): void {
  const model = l.saveModel();
  out.step('model', () => out.text('model', writeJson(model), c.json));
  const file = (b: Uint8Array) => (c.json.includes('NaN') ? oneNaN(b) : b);
  out.step('ubj', () => out.numbers('ubj', file(writeUbjson(model)), file(bytes(c.ubj))));
  out.step('config', () => out.text('config', writeJson(l.saveConfig()), c.config));
  c.evals.forEach((want: string, i: number) => out.text('evaluation', evals[i], want.replaceAll('-nan', 'nan')));

  const options = { range: { begin: 0, end: 0 }, approximate: false, training: false, strictShape: false } as const;
  const predict = (what: string, want: any, change: object, data = test, from = l) => {
    if (!want || want.error) return;
    out.step(what, () => {
      const p = from.predict(data, { ...options, kind: 'value', ...change } as Parameters<Learner['predict']>[1]);
      out.json(`${what} shape`, p.shape, want.shape);
      out.numbers(what, p.values, floats(want.data as string));
    });
  };
  predict('value', c.value, {});
  predict('margin', c.margin, { kind: 'margin' });
  predict('value on train', c.valueOnTrain, {}, train);
  predict('leaf', c.leaf, { kind: 'leaf' });
  predict('contributions', c.contributions, { kind: 'contributions' });
  predict('approximate', c.approximate, { kind: 'contributions', approximate: true });
  predict('interactions', c.interactions, { kind: 'interactions' });
  if (c.range) predict('range', c.valueInRange, { range: { begin: c.range[0], end: c.range[1] } });
  out.step('strict shape', () =>
    out.json('strict shape', l.predict(test, { ...options, kind: 'value', strictShape: true }).shape, c.strictShape),
  );
  compareReports(out, c, l);

  if (c.slice) out.step('slice', () => out.text('slice', text(l.slice(c.range[0], c.range[1], 1)), c.slice));
  out.step('load', () => {
    const fromText = new Learner();
    fromText.loadModel(parseJson(c.json));
    const loaded = c.loaded ?? c.json;
    out.text('model loaded from JSON', text(fromText), loaded);
    predict('value of the loaded model', c.value, {}, test, fromText);
    const fromBytes = new Learner();
    fromBytes.loadModel(parseUbjson(bytes(c.ubj)));
    out.text('model loaded from UBJSON', text(fromBytes), loaded);
    if (loaded === c.json) out.numbers('file of the model loaded from UBJSON', file(writeUbjson(fromBytes.saveModel())), file(bytes(c.ubj)));
  });
  if (typeof c.continued === 'string') {
    out.step('continued', () => {
      const more = l.copy();
      more.update(train, c.rounds);
      out.text('continued', text(more), c.continued);
    });
  }
  if (c.refresh) {
    out.step('refresh', () => {
      const r = new Learner();
      r.loadModel(parseUbjson(bytes(c.ubj)));
      r.configure(args(c.refresh.params));
      for (let i = 0; i < c.rounds; ++i) r.update(train, i);
      out.text('refresh', text(r), c.refresh.json);
    });
  }
}

/** Dumps and feature scores. */
function compareReports(out: Differences, c: any, l: Learner): void {
  const names = c.names ?? [];
  const fails = (what: string, run: () => unknown, want: { error: string }) => {
    try {
      run();
      out.list.push(`${what} worked, the reference says: ${want.error}`);
    } catch {
      // Expected.
    }
  };
  for (const [kind, want] of Object.entries<any>(c.dumps)) {
    const [format, stats] = kind.split(' ');
    const run = () => l.dump({ names, types: c.types }, stats === 'with', format as DumpFormat);
    if (want.error) fails(`dump ${kind}`, run, want);
    // The sign of NaN, which C++ prints, does not exist here.
    else out.step(`dump ${kind}`, () => out.json(`dump ${kind}`, run(), want.map((tree: string) => tree.replaceAll('-nan', 'nan'))));
  }
  for (const [kind, want] of Object.entries<any>(c.scores)) {
    const run = () => l.featureScores(kind as ImportanceType, null);
    if (want.error) {
      fails(`score ${kind}`, run, want);
      continue;
    }
    out.step(`score ${kind}`, () => {
      const { features, scores } = run();
      const per = scores.length / Math.max(1, features.length);
      const got = Array.from(features, (f, i) => [
        names[f] ?? `f${f}`,
        per === 1 ? scores[i] : Array.from(scores.slice(i * per, (i + 1) * per)),
      ]);
      out.json(`score ${kind}`, Object.fromEntries(got), want);
    });
  }
}
