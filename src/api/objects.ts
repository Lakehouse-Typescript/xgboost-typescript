/** Safe access to plain objects whose keys come from the user. */
import { toCamel } from '../config/spec.ts';
import { invalidParam, show } from '../errors.ts';

/** Value of an own property. Names such as `constructor` never reach the prototype. */
export function own<T>(o: Readonly<Record<string, T>>, key: string): T | undefined {
  return Object.hasOwn(o, key) ? o[key] : undefined;
}

/** True for arrays and typed arrays. Unlike a check of `length`, no record with a column of this name passes. */
export function isArray(v: unknown): v is ArrayLike<unknown> {
  return Array.isArray(v) || (ArrayBuffer.isView(v) && !(v instanceof DataView));
}

/** What stands in place of an object with names, or null for such an object. A `Map` or a `DMatrix` would be ignored without a word. */
export function notNamed(value: unknown): string | null {
  if (value === null) return 'null';
  if (typeof value !== 'object') return typeof value;
  if (isArray(value)) return 'an array';
  if (Object.keys(value).length > 0) return null;
  const type: object | null = Object.getPrototypeOf(value);
  if (type === null || Object.getPrototypeOf(type) === null) return null;
  const { constructor } = type as { constructor?: unknown };
  const name = typeof constructor === 'function' && constructor !== Object ? constructor.name : '';
  return `${name === '' ? 'an object' : `a ${name}`} without properties of its own`;
}

/**
 * Plain copy with the entries of the prototype too, which are defaults of yours or the getters of a class. Those do
 * not list their names, so `known` does.
 */
export function readAll<T extends object>(o: T, known: readonly string[]): T {
  const out: Record<string, unknown> = {};
  const from = o as Readonly<Record<string, unknown>>;
  for (const name in from) {
    const value = from[name];
    // Methods, which older compilers list too.
    if (typeof value === 'function' && !Object.hasOwn(from, name)) continue;
    put(out, name, value);
  }
  for (const name of known) if (name in from && !Object.hasOwn(out, name)) put(out, name, from[name]);
  return out as T;
}

/** Copy without the entries that are `null`, which stands for the default like `None` in Python. */
export function withoutNulls<T extends object>(o: T): T {
  const out = { ...o };
  for (const name of Object.keys(out) as (keyof T)[]) if (out[name] === null) delete out[name];
  return out;
}

/** What an option holds. `true` leaves the check to the code that uses the option. */
export type Kind = true | 'boolean' | 'number' | 'string' | 'function' | 'object';

/** Rejects a value of another kind where there is a value. */
export function checkKind(name: string, value: unknown, kind: Kind): void {
  if (kind === true || value === undefined || value === null) return;
  if (kind === 'object') {
    const wrong = notNamed(value);
    if (wrong !== null) throw invalidParam(`\`${name}\` is an object with a name for every entry, received ${wrong}.`);
  } else if (typeof value !== kind) throw invalidParam(`\`${name}\` is a ${kind}, received ${show(value)}.`);
}

/** Adds an own property, whatever its name. */
export function put<T>(o: Record<string, T>, key: string, value: T): T {
  Object.defineProperty(o, key, { value, enumerable: true, writable: true, configurable: true });
  return value;
}

/** Names that JavaScript lists in the order they were added. Whole numbers always come first. */
export function checkOrdered(what: string, names: readonly string[]): void {
  const bad = names.find((n) => /^(0|[1-9]\d*)$/.test(n));
  if (bad !== undefined) {
    throw invalidParam(`${what} need names other than whole numbers, which lose their place in an object. Rename "${bad}".`);
  }
}

function distance(a: string, b: string): number {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; ++i) {
    const next = [i];
    for (let j = 1; j <= b.length; ++j) {
      next.push(Math.min(next[j - 1]! + 1, row[j]! + 1, row[j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1)));
    }
    row = next;
  }
  return row[b.length]!;
}

/** Text that proposes the most similar name, or nothing. */
export function suggestion(name: string, known: readonly string[]): string {
  const plain = name.replaceAll('_', '').toLowerCase();
  let best = '';
  let least = Math.max(2, Math.floor(name.length / 3)) + 1;
  for (const n of known) {
    const d = distance(plain, n.toLowerCase());
    if (d < least) {
      least = d;
      best = n;
    }
  }
  return best === '' ? '' : ` Did you mean \`${best}\`?`;
}

/** @internal */
export const NOT_NEEDED = 'Columns with text or the feature type "c" are categorical without it.';

/** Options of the Python package that have another name here, or another place. */
const PYTHON: Readonly<Record<string, string>> = {
  obj: 'customObjective',
  feval: 'customMetrics',
  dataName: 'data',
  metricName: 'metric',
  ntreeLimit: 'iterationRange',
  dumpFormat: 'format',
  evalsResult: 'The result of `train` has the scores as `history`, that of `cv` as `train` and `test`, and estimators have them as `evalsResult`.',
  learningRates: 'Use the callback `learningRateSchedule`.',
  predLeaf: 'Use the method `predictLeaf`.',
  predContribs: 'Use the method `predictContributions`.',
  approxContribs: 'Use the option `approximate` of the method `predictContributions`.',
  predInteractions: 'Use the method `predictInteractions`.',
  outputMargin: 'It is an option of `predict` of a `Booster`. Estimators have the method `predictMargin`.',
  validateFeatures: 'Features are always checked.',
  enableCategorical: NOT_NEEDED,
  nthread: 'It is a parameter of the model, and an option of `new QuantileDMatrix`.',
  sampleWeightEvalSet: 'Entries of `evalSet` have a `sampleWeight`.',
  baseMarginEvalSet: 'Entries of `evalSet` have a `baseMargin`.',
  evalQid: 'Entries of `evalSet` have a `qid`.',
  evalGroup: 'Entries of `evalSet` have a `group`.',
};

/** Where to find an option of the Python package, or an empty text. */
function fromPython(name: string, known: object): string {
  if (Object.hasOwn(known, name)) return '';
  const here = own(PYTHON, name) ?? '';
  if (here.includes(' ')) return ` ${here}`;
  return Object.hasOwn(known, here) ? ` It is called \`${here}\` here.` : '';
}

/**
 * Rejects misspelled options and values of another kind. The type of `known` makes the compiler complain when an
 * entry is missing. `params` lists names that belong to the constructor. Returns the options without those that
 * are `null`.
 */
export function checkOptions<T extends object>(where: string, options: T, known: Readonly<Record<keyof T, Kind>>, params: readonly string[] = []): T {
  const wrong = notNamed(options);
  if (wrong !== null) throw invalidParam(`The options of \`${where}\` are an object such as \`{ ${Object.keys(known)[0]}: … }\`, received ${wrong}.`);
  const names = Object.keys(known);
  const out = readAll(options, names);
  for (const [name, value] of Object.entries(out)) {
    if (Object.hasOwn(known, name)) {
      checkKind(name, value, known[name as keyof T]);
      continue;
    }
    const camel = toCamel(name);
    const place = params.includes(camel) ? ` \`${camel}\` is a parameter of the constructor.` : fromPython(camel, known) || suggestion(name, names);
    throw invalidParam(`\`${where}\` has no option \`${name}\`.${place}`);
  }
  return withoutNulls(out);
}

/** Rejects anything but a whole number of at least `least` where there is a value. */
export function checkCount(name: string, value: unknown, least = 0): void {
  if (value === undefined || value === null || (Number.isInteger(value) && (value as number) >= least)) return;
  throw invalidParam(`\`${name}\` is a whole number of at least ${least}, received ${show(value)}.`);
}

/** Rejects anything but a boolean or a whole number that says how often to print. */
export function checkPeriod(name: string, value: unknown): void {
  if (value === undefined || value === null || typeof value === 'boolean' || (Number.isInteger(value) && (value as number) >= 0)) return;
  throw invalidParam(`\`${name}\` is a boolean or the number of rounds between two lines, received ${show(value)}.`);
}

/** Rejects anything but a function. */
export function checkFunction(name: string, value: unknown): void {
  if (typeof value !== 'function') throw invalidParam(`${name} is a function, received ${show(value)}.`);
}
