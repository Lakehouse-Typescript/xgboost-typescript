/** Labels, weights and other information about the rows of a table. */
import type { Targets } from '../data/dataset.ts';
import { invalidData, show, type XGBoostError } from '../errors.ts';
import { requireList } from './input.ts';
import type { Kind } from './objects.ts';

/** Values in row-major order with the number of rows and columns. */
export interface ShapedLabels {
  /** Values of the first row, then those of the second and so on. */
  readonly data: ArrayLike<number | bigint | boolean>;
  /** Number of rows and columns. */
  readonly shape: readonly [rows: number, cols: number];
}

/** One value per row, or rows of values when there are several targets. */
export type LabelInput = ArrayLike<number | bigint | boolean> | readonly ArrayLike<number>[] | ShapedLabels;

/** Information about the rows and columns besides the feature values. */
export interface MetaInfo {
  /** Target of every row. Rows of values describe several targets. */
  label?: LabelInput | null | undefined;
  /** Weight of every row, or of every query group when groups are set. */
  weight?: ArrayLike<number> | null | undefined;
  /** Margin to start from, one value per row or per row and output. Replaces the intercept. */
  baseMargin?: LabelInput | null | undefined;
  /** Number of rows in every query group. */
  group?: ArrayLike<number | bigint> | null | undefined;
  /** Query of every row in ascending order, an alternative to `group`. */
  qid?: ArrayLike<number | bigint> | null | undefined;
  /** Lower end of the label interval for `survival:aft`. */
  labelLowerBound?: ArrayLike<number> | null | undefined;
  /** Upper end of the label interval for `survival:aft`, `Infinity` for censored rows. */
  labelUpperBound?: ArrayLike<number> | null | undefined;
  /** Weight of every column in column sampling. */
  featureWeights?: ArrayLike<number> | null | undefined;
}

/** Query groups are identified by their row offsets. */
export interface Info {
  readonly labels: Targets | null;
  readonly weights: Float32Array | null;
  readonly baseMargin: Targets | null;
  readonly groupPtr: Uint32Array | null;
  readonly labelLowerBound: Float32Array | null;
  readonly labelUpperBound: Float32Array | null;
  readonly featureWeights: Float32Array | null;
}

export const NO_INFO: Info = {
  labels: null,
  weights: null,
  baseMargin: null,
  groupPtr: null,
  labelLowerBound: null,
  labelUpperBound: null,
  featureWeights: null,
};
export const INFO_OPTIONS: Readonly<Record<keyof MetaInfo, Kind>> = {
  label: true,
  weight: true,
  baseMargin: true,
  group: true,
  qid: true,
  labelLowerBound: true,
  labelUpperBound: true,
  featureWeights: true,
};

function isRows(v: unknown): v is readonly ArrayLike<number>[] {
  return Array.isArray(v) && typeof v[0] === 'object' && v[0] !== null;
}

function toTargets(name: string, input: LabelInput, nRow: number): Targets {
  if (typeof input !== 'object') throw notNumbers(name);
  let values: Float32Array;
  let rows: number;
  let cols: number;
  if (isRows(input)) {
    rows = input.length;
    cols = input[0]!.length;
    values = new Float32Array(rows * cols);
    input.forEach((row, r) => {
      if (row?.length !== cols) throw invalidData(`Every row of \`${name}\` needs ${cols} values, row ${r} has ${row?.length ?? 'none'}.`);
      for (let c = 0; c < cols; ++c) values[r * cols + c] = toNumber(name, row[c]);
    });
  } else if ('shape' in input) {
    [rows, cols] = input.shape;
    values = toFloats(name, input.data);
    if (values.length !== rows * cols) {
      throw invalidData(`The shape [${rows}, ${cols}] of \`${name}\` needs ${rows * cols} values, received ${values.length}.`);
    }
  } else {
    values = toFloats(name, input);
    rows = values.length;
    cols = 1;
  }
  if (rows !== nRow) throw invalidData(`\`${name}\` needs one entry for each of the ${nRow} rows, received ${rows}.`);
  return { values, cols: Math.max(cols, 1) };
}

function notNumbers(name: string): XGBoostError {
  return invalidData(`\`${name}\` must be an array of numbers.`);
}

function toNumber(name: string, v: unknown): number {
  if (typeof v === 'number') return v;
  if (typeof v === 'boolean' || typeof v === 'bigint') return Number(v);
  throw invalidData(`\`${name}\` holds numbers, received ${show(v)}.`);
}

function toFloats(name: string, input: ArrayLike<number | bigint | boolean>): Float32Array {
  if (typeof input !== 'object' || typeof input.length !== 'number') throw notNumbers(name);
  if (ArrayBuffer.isView(input) && !(input instanceof BigInt64Array || input instanceof BigUint64Array)) {
    return Float32Array.from(input as unknown as ArrayLike<number>);
  }
  const out = new Float32Array(input.length);
  for (let i = 0; i < out.length; ++i) out[i] = toNumber(name, input[i]);
  return out;
}

function toOffsets(info: Pick<MetaInfo, 'group' | 'qid'>, nRow: number): Uint32Array | null {
  const group = info.group ?? null;
  const qid = info.qid ?? null;
  if (group !== null && qid !== null) throw invalidData('Query groups are given either by `group` or by `qid`.');
  if (group !== null) {
    requireList('`group`', group);
    const ptr = new Uint32Array(group.length + 1);
    for (let i = 0; i < group.length; ++i) {
      const n = typeof group[i] === 'bigint' ? Number(group[i]) : (group[i] as number);
      if (!Number.isInteger(n) || n < 0) throw invalidData(`\`group\` holds numbers of rows, received ${group[i]}.`);
      ptr[i + 1] = ptr[i]! + n;
    }
    if (ptr[group.length] !== nRow) {
      throw invalidData(`The query groups cover ${ptr[group.length]} rows, the data has ${nRow}.`);
    }
    return ptr;
  }
  if (qid === null) return null;
  requireList('`qid`', qid);
  if (qid.length !== nRow) throw invalidData(`\`qid\` needs one entry for each of the ${nRow} rows, received ${qid.length}.`);
  const ptr = [0];
  for (let i = 0; i < qid.length; ++i) {
    if (typeof qid[i] !== 'bigint' && !Number.isFinite(qid[i])) throw invalidData(`\`qid\` holds numbers, entry ${i} is ${qid[i]}.`);
    if (i === 0) continue;
    if (qid[i]! < qid[i - 1]!) throw invalidData('`qid` must be in ascending order. Sort the rows by query first.');
    if (qid[i] !== qid[i - 1]) ptr.push(i);
  }
  ptr.push(nRow);
  return Uint32Array.from(ptr);
}

function checkValues(name: string, v: Float32Array, ok: (x: number) => boolean, rule: string): void {
  const i = v.findIndex((x) => !ok(x));
  if (i >= 0) throw invalidData(`\`${name}\` must be ${rule}, entry ${i} is ${v[i]}.`);
}

const finite = Number.isFinite as (v: number) => boolean;
const size = (v: number): boolean => v >= 0 && v < Infinity;
const SIZE = 'finite and at least 0';

/** Accepts a flat array with several values per row besides the shapes of labels. */
function toMargins(input: LabelInput, nRow: number): Targets {
  if (typeof input === 'object' && !isRows(input) && !('shape' in input) && nRow > 0 && input.length !== nRow && input.length % nRow === 0) {
    return { values: toFloats('baseMargin', input), cols: input.length / nRow };
  }
  return toTargets('baseMargin', input, nRow);
}

/** Checks information about the rows and columns and adds it to what is known `before`. */
export function readInfo(info: MetaInfo, before: Info, { numRows, numCols }: { readonly numRows: number; readonly numCols: number }): Info {
  const next: { -readonly [K in keyof Info]: Info[K] } = { ...before };
  const column = (name: string, v: ArrayLike<number>, size: number, of: string): Float32Array => {
    const out = toFloats(name, v);
    if (out.length !== size) throw invalidData(`\`${name}\` needs ${size} entries, one per ${of}, received ${out.length}.`);
    return out;
  };
  if (info.label !== undefined) next.labels = info.label === null ? null : toTargets('label', info.label, numRows);
  if (info.baseMargin !== undefined) {
    next.baseMargin = info.baseMargin === null ? null : toMargins(info.baseMargin, numRows);
  }
  if (info.group !== undefined || info.qid !== undefined) next.groupPtr = toOffsets(info, numRows);
  if (info.weight !== undefined) next.weights = info.weight === null ? null : toFloats('weight', info.weight);
  if (info.labelLowerBound !== undefined) {
    next.labelLowerBound = info.labelLowerBound === null ? null : column('labelLowerBound', info.labelLowerBound, numRows, 'row');
  }
  if (info.labelUpperBound !== undefined) {
    next.labelUpperBound = info.labelUpperBound === null ? null : column('labelUpperBound', info.labelUpperBound, numRows, 'row');
  }
  if (info.featureWeights !== undefined) {
    next.featureWeights = info.featureWeights === null ? null : column('featureWeights', info.featureWeights, numCols, 'column');
  }
  if (next.labels !== null) checkValues('label', next.labels.values, finite, 'finite');
  if (next.weights !== null) {
    checkValues('weight', next.weights, size, SIZE);
    const groups = next.groupPtr === null ? null : next.groupPtr.length - 1;
    if (next.weights.length !== (groups ?? numRows)) {
      throw invalidData(
        groups === null
          ? `\`weight\` needs one entry for each of the ${numRows} rows, received ${next.weights.length}.`
          : `\`weight\` needs one entry for each of the ${groups} query groups, received ${next.weights.length}.`,
      );
    }
  }
  if (next.featureWeights !== null) checkValues('featureWeights', next.featureWeights, size, SIZE);
  const { labelLowerBound: low, labelUpperBound: high } = next;
  if (low !== null) checkValues('labelLowerBound', low, size, SIZE);
  if (high !== null) checkValues('labelUpperBound', high, (v) => v >= 0, 'at least 0');
  const row = low === null || high === null ? -1 : low.findIndex((v, i) => v > high[i]!);
  if (row >= 0) throw invalidData(`The label interval of row ${row} ends at ${high![row]}, before it starts at ${low![row]}. Set both bounds together.`);
  return next;
}

/** Information about the given rows. */
export function sliceInfo(info: Info, rows: Uint32Array): Info {
  const pick = (v: Float32Array | null, at: ArrayLike<number> = rows): Float32Array | null =>
    v === null ? null : Float32Array.from(at, (r) => v[r]!);
  const pickRows = (t: Targets | null): Targets | null => {
    if (t === null) return null;
    const values = new Float32Array(rows.length * t.cols);
    rows.forEach((r, i) => values.set(t.values.subarray(r * t.cols, (r + 1) * t.cols), i * t.cols));
    return { values, cols: t.cols };
  };
  const queries = info.groupPtr === null ? null : wholeQueries(info.groupPtr, rows);
  return {
    labels: pickRows(info.labels),
    weights: queries === null ? pick(info.weights) : pick(info.weights, queries.numbers),
    baseMargin: pickRows(info.baseMargin),
    groupPtr: queries === null ? null : queries.offsets,
    labelLowerBound: pick(info.labelLowerBound),
    labelUpperBound: pick(info.labelUpperBound),
    featureWeights: info.featureWeights,
  };
}

const NAMES: Readonly<Record<keyof Info, keyof MetaInfo>> = {
  labels: 'label',
  weights: 'weight',
  baseMargin: 'baseMargin',
  groupPtr: 'group',
  labelLowerBound: 'labelLowerBound',
  labelUpperBound: 'labelUpperBound',
  featureWeights: 'featureWeights',
};

/** Puts the information about batches of rows together. */
export class InfoStack {
  private readonly parts: Info[] = [];
  private readonly offsets = [0];
  private lastQuery: number | bigint | null = null;

  /** Takes the information about the next rows, with their `qid` where they have one. */
  add(own: Info, qid: MetaInfo['qid']): void {
    const first = this.parts[0];
    if (first !== undefined) {
      for (const key of Object.keys(NAMES) as (keyof Info)[]) {
        if ((own[key] === null) !== (first[key] === null)) {
          throw invalidData(`It has ${own[key] === null ? 'no' : 'a'} \`${NAMES[key]}\`, unlike the batches before.`);
        }
      }
      for (const key of ['labels', 'baseMargin'] as const) {
        const [a, b] = [first[key]?.cols, own[key]?.cols];
        if (a !== b) throw invalidData(`\`${NAMES[key]}\` has ${b} values per row, in the batches before it has ${a}.`);
      }
    }
    if (own.groupPtr !== null) this.addQueries(own.groupPtr, qid ?? null, own.weights !== null);
    this.parts.push(own);
  }

  /** The query of `qid` may go on in the next batch. */
  private addQueries(ptr: Uint32Array, qid: ArrayLike<number | bigint> | null, weighted: boolean): void {
    const { offsets, lastQuery } = this;
    const rows = offsets[offsets.length - 1]!;
    const first = qid?.[0] ?? null;
    if (first !== null && lastQuery !== null && first <= lastQuery) {
      if (first < lastQuery) throw invalidData('`qid` must be in ascending order over all batches.');
      if (weighted) {
        throw invalidData(`Query ${first} goes on from the batch before. A query has one weight, so keep its rows in one batch.`);
      }
      offsets.pop();
    }
    this.lastQuery = qid?.[qid.length - 1] ?? null;
    for (let q = 1; q < ptr.length; ++q) offsets.push(rows + ptr[q]!);
  }

  /** The information about all rows. Lets go of the parts. */
  finish(): Info {
    const parts = this.parts.splice(0);
    const stack = (values: readonly (Float32Array | null | undefined)[]): Float32Array | null => {
      if (!values[0]) return null;
      const out = new Float32Array(values.reduce((n, v) => n + v!.length, 0));
      values.reduce((at, v) => (out.set(v!, at), at + v!.length), 0);
      return out;
    };
    const stackRows = (key: 'labels' | 'baseMargin'): Targets | null => {
      const values = stack(parts.map((p) => p[key]?.values));
      return values === null ? null : { values, cols: parts[0]![key]!.cols };
    };
    return {
      labels: stackRows('labels'),
      weights: stack(parts.map((p) => p.weights)),
      baseMargin: stackRows('baseMargin'),
      groupPtr: parts[0]?.groupPtr ? Uint32Array.from(this.offsets) : null,
      labelLowerBound: stack(parts.map((p) => p.labelLowerBound)),
      labelUpperBound: stack(parts.map((p) => p.labelUpperBound)),
      featureWeights: null,
    };
  }
}

/** Query groups of a selection of rows, which has to consist of complete groups. */
function wholeQueries(ptr: Uint32Array, rows: Uint32Array): { numbers: number[]; offsets: Uint32Array } {
  const query = new Uint32Array(ptr[ptr.length - 1]!);
  for (let q = 0; q + 1 < ptr.length; ++q) query.fill(q, ptr[q]!, ptr[q + 1]!);
  const numbers: number[] = [];
  const offsets = [0];
  for (let at = 0; at < rows.length; ) {
    const q = query[rows[at]!]!;
    const size = ptr[q + 1]! - ptr[q]!;
    const own = new Set(rows.subarray(at, at + size));
    if (own.size !== size || [...own].some((r) => query[r] !== q)) {
      throw invalidData(
        `The selection takes query group ${q} apart. Select all of its ${size} rows in a sequence, or remove the groups first with \`set({ group: null, weight: null })\`.`,
      );
    }
    numbers.push(q);
    offsets.push((at += size));
  }
  return { numbers, offsets: Uint32Array.from(offsets) };
}

