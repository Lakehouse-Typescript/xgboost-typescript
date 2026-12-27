/** Conversion of the accepted data shapes to the internal matrix. */
import { Categories } from '../data/categories.ts';
import { countPresent, type FeatureMatrix } from '../data/matrix.ts';
import { XGBoostError, invalidData, invalidParam, show } from '../errors.ts';
import { argsortStable } from '../math/sort.ts';
import type { FeatureType } from '../tree/dump.ts';
import { warn } from '../warnings.ts';
import { isArray, notNamed, own, suggestion } from './objects.ts';

/** Value of a named column. Strings make the column categorical, `null` and `undefined` are missing. */
export type CellValue = number | string | boolean | bigint | null | undefined;

/** Rows of numbers. `null`, `undefined` and `NaN` are missing values. */
export type RowsInput = readonly ArrayLike<number | null | undefined>[];

/** Dense values in row-major order. */
export interface DenseInput {
  /** Values of the first row, then those of the second and so on. */
  readonly data: ArrayLike<number | null | undefined>;
  /** Number of rows and columns. */
  readonly shape: readonly [rows: number, cols: number];
}

/** Compressed sparse rows or columns, in any order, with one value per cell. Entries that are not listed are missing values. */
export interface SparseInput {
  /** `csr` for compressed rows, `csc` for compressed columns. */
  readonly format: 'csr' | 'csc';
  /** Start of every row (`csr`) or column (`csc`) in `indices` and `data`, plus the end. */
  readonly indptr: ArrayLike<number>;
  /** Column (`csr`) or row (`csc`) of every value. */
  readonly indices: ArrayLike<number>;
  /** The values. */
  readonly data: ArrayLike<number | null | undefined>;
  /** Number of rows and columns. */
  readonly shape: readonly [rows: number, cols: number];
}

/** Named columns of equal length. */
export interface ColumnsInput {
  /** Values of every column by name. */
  readonly columns: Readonly<Record<string, ArrayLike<CellValue>>>;
}

/**
 * One row as an object, of any interface or type. Every property holds a {@link CellValue}: a number,
 * string, boolean, bigint, `null` or `undefined`.
 */
export interface RecordInput {
  // `any` admits interfaces, which TypeScript keeps apart from other index signatures.
  readonly [name: string]: any;
  /** Keeps arrays out. */
  readonly [Symbol.iterator]?: never;
}

/**
 * One object per row. Properties become columns in the order they first appear, names that are whole
 * numbers come first. In training data a record without a property has a missing value there, like
 * `null`. Prediction needs every feature of the model in every record.
 */
export type RecordsInput = readonly RecordInput[];

/** Table in the shape of Apache Arrow's `Table`. */
export interface ArrowTableInput {
  /** Number of rows. */
  readonly numRows: number;
  /** Names of the columns. */
  readonly schema: { readonly fields: readonly { readonly name: string; readonly type?: unknown }[] };
  /** Column at a position. */
  getChildAt(index: number): { readonly length?: number; get(row: number): unknown } | null;
}

/** Everything a {@link DMatrix} can be built from. */
export type MatrixInput = RowsInput | DenseInput | SparseInput | ColumnsInput | RecordsInput | ArrowTableInput;

export interface ParsedMatrix {
  matrix: FeatureMatrix;
  names: readonly string[] | null;
  types: readonly FeatureType[] | null;
  categories: Categories;
}

export interface ParseOptions {
  readonly missing: number;
  /** Names of the columns. They pick the columns of named input, in this order. */
  readonly names: readonly string[] | null;
  /** Types by position, or by name for named columns. */
  readonly types: readonly FeatureType[] | Readonly<Record<string, FeatureType>> | null;
  /** Every record needs all of the features. */
  readonly complete?: boolean | undefined;
  /** Categories that a model does not know are missing values. */
  readonly lenient?: boolean | undefined;
  /** Integers in categorical columns are codes instead of category values. */
  readonly rawCodes?: boolean | undefined;
  /** The result lives shorter than the input and may refer to its arrays. */
  readonly borrow?: boolean | undefined;
  /** The input is a part of the rows. Records in it may lack a column altogether, and notices wait for the rest. */
  readonly partial?: boolean | undefined;
}

const FEATURE_TYPES: readonly string[] = ['i', 'q', 'int', 'float', 'c'];

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null;
}

function isList(v: unknown): v is ArrayLike<unknown> {
  return isObject(v) && typeof v['length'] === 'number';
}

/** Rejects anything but a list of values. */
export function requireList(name: string, v: unknown): void {
  if (!isList(v)) throw invalidData(`${name} must be an array, received ${v === null ? 'null' : typeof v}.`);
}

/** True when the input carries column names. */
export function isNamed(input: MatrixInput): input is ColumnsInput | RecordsInput | ArrowTableInput {
  if (Array.isArray(input)) return isObject(input[0]) && !isArray(input[0]);
  return isObject(input) && ('columns' in input || 'schema' in input);
}

/** Number of columns of input without names. */
export function countColumns(input: MatrixInput): number | undefined {
  if (Array.isArray(input)) return (input as RowsInput)[0]?.length;
  return isObject(input) && 'shape' in input ? (input as DenseInput).shape[1] : undefined;
}

/** Number of rows of input that has the right shape. */
export function countRows(input: MatrixInput): number | undefined {
  if (Array.isArray(input)) return input.length;
  if (!isObject(input)) return undefined;
  return 'shape' in input ? (input as DenseInput).shape?.[0] : isNamed(input) ? namedColumns(input).nRow : undefined;
}

/** Names of the columns of named input. */
export function columnNames(input: ColumnsInput | RecordsInput | ArrowTableInput): readonly string[] {
  return namedColumns(input).names;
}

export function parseMatrix(input: MatrixInput, o: ParseOptions): ParsedMatrix {
  if (typeof o.missing !== 'number') throw invalidParam(`\`missing\` is the number that marks missing values, received ${typeof o.missing}.`);
  if (o.names !== null) checkList('names', o.names);
  const parsed = isNamed(input)
    ? parseNamed(namedColumns(input, o.complete), o, o.partial === true && Array.isArray(input))
    : parseNumeric(input as RowsInput | DenseInput | SparseInput, o);
  if (parsed.names !== null) checkFeatureNames(parsed.names);
  if (parsed.types?.includes('c')) checkCodes(parsed.matrix, parsed.types);
  return parsed;
}

/** Marks the categorical columns, or returns null when there are none. */
export const markCategorical = (types: readonly FeatureType[] | null): Uint8Array | null =>
  types?.includes('c') ? Uint8Array.from(types, (t) => (t === 'c' ? 1 : 0)) : null;

/** Rejects anything but an array of feature names or types. */
export function checkList(what: string, list: unknown): void {
  if (!Array.isArray(list)) throw invalidData(`Feature ${what} are an array of strings, received ${typeof list}.`);
}

export function checkFeatureNames(names: readonly string[]): void {
  checkList('names', names);
  if (new Set(names).size !== names.length) throw invalidData('Feature names must be unique.');
  for (const name of names) {
    if (typeof name !== 'string' || /[[\]<]/.test(name)) {
      throw invalidData(`Feature names are strings without "[", "]" and "<", received ${show(name)}.`);
    }
  }
}

function checkCodes(m: FeatureMatrix, types: readonly FeatureType[]): void {
  const check = (v: number, f: number): void => {
    if (types[f] === 'c' && !(v >= 0 && v < 16777216)) {
      throw invalidData(`Categories are integers from 0 to 16777215. Column ${f} contains ${v}.`);
    }
  };
  if (m.kind === 'dense') {
    for (let i = 0; i < m.values.length; ++i) if (m.values[i] === m.values[i]) check(m.values[i]!, i % m.nCol);
  } else for (let i = 0; i < m.nnz; ++i) check(m.values[i]!, m.indices[i]!);
}

// ---------------------------------------------------------------- matrices of numbers

function parseNumeric(input: RowsInput | DenseInput | SparseInput, o: ParseOptions): ParsedMatrix {
  const matrix = Array.isArray(input)
    ? fromRows(input as RowsInput, o)
    : !isObject(input) || !('shape' in input)
      ? unknownInput()
      : 'format' in input || 'indptr' in input
        ? fromSparse(input as SparseInput, o)
        : fromDense(input as DenseInput, o);
  if (o.names !== null && o.names.length !== matrix.nCol) {
    throw invalidData(`The data has ${matrix.nCol} columns, \`featureNames\` lists ${o.names.length}.`);
  }
  const types = typesOf(o.types, null, matrix.nCol) as FeatureType[] | null;
  return { matrix, names: o.names?.slice() ?? null, types, categories: Categories.none };
}

function unknownInput(): never {
  throw invalidData(
    'Pass rows of numbers, records, `{ columns }`, `{ data, shape }`, `{ format, indptr, indices, data, shape }` or an Arrow table.',
  );
}

/** Checks the given types and puts them in the order of the columns, some of which may have none. */
export function typesOf(types: ParseOptions['types'], names: readonly string[] | null, nCol: number): (FeatureType | undefined)[] | null {
  if (types === null) return null;
  if (Array.isArray(types)) {
    if (types.length !== nCol) throw invalidData(`Expected ${nCol} feature types, received ${types.length}.`);
    for (const t of types) checkType(t);
    return types.slice();
  }
  const wrong = notNamed(types);
  if (wrong !== null) throw invalidData(`Feature types are an array, or an object with a type by column name, received ${wrong}.`);
  if (names === null) throw invalidData('Feature types by name need named columns.');
  return names.map((n) => {
    const type = own(types as Record<string, FeatureType>, n);
    if (type !== undefined) checkType(type);
    return type;
  });
}

export function checkType(t: unknown): void {
  if (!FEATURE_TYPES.includes(t as string)) {
    throw invalidData(`Unknown feature type ${show(t)}. Available: ${FEATURE_TYPES.join(', ')}.`);
  }
}

function shapeOf(shape: readonly number[]): [number, number] {
  requireList('`shape`', shape);
  const [rows, cols] = shape;
  if (shape.length !== 2 || !Number.isInteger(rows) || !Number.isInteger(cols) || rows! < 0 || cols! < 0) {
    throw invalidData(`\`shape\` is the number of rows and columns, received [${shape.join(', ')}].`);
  }
  return [rows!, cols!];
}

function dense(values: Float32Array, nRow: number, nCol: number): FeatureMatrix {
  return { kind: 'dense', nRow, nCol, nnz: countPresent(values), values };
}

/** Single precision copy. Values that equal `missing` in single precision, `null` and `undefined` become NaN. */
function toFloats(source: ArrayLike<unknown>, o: ParseOptions, where: (i: number) => string): Float32Array {
  const marker = Math.fround(o.missing);
  if (o.borrow && source instanceof Float32Array && marker !== marker) return source;
  let values: Float32Array;
  if (ArrayBuffer.isView(source) && !(source instanceof BigInt64Array || source instanceof BigUint64Array)) {
    values = new Float32Array(source as unknown as ArrayLike<number>);
  } else {
    values = new Float32Array(source.length);
    for (let i = 0; i < values.length; ++i) {
      const v = source[i];
      if (typeof v === 'number') values[i] = v;
      else if (v === null || v === undefined) values[i] = NaN;
      else if (typeof v === 'boolean' || typeof v === 'bigint') values[i] = Number(v);
      else throw invalidData(`${where(i)} is ${describe(v)}. Use records or \`{ columns }\` for text.`);
    }
  }
  if (marker === marker) for (let i = 0; i < values.length; ++i) if (values[i] === marker) values[i] = NaN;
  return values;
}

function fromRows(rows: RowsInput, { missing, borrow }: ParseOptions): FeatureMatrix {
  const first = rows[0];
  const nCol = first?.length ?? 0;
  // A single typed row is already a contiguous matrix when no marker needs replacing.
  if (borrow && rows.length === 1 && first instanceof Float32Array && Number.isNaN(missing)) return dense(first, 1, nCol);
  const values = new Float32Array(rows.length * nCol);
  for (let r = 0; r < rows.length; ++r) {
    const row = rows[r]!;
    if (!isList(row)) throw invalidData(`Row ${r} is ${describe(row)}. Pass a list of rows, also for a single one: \`[[1, 2, 3]]\`.`);
    if (row.length !== nCol) {
      throw invalidData(`Every row needs the same number of values. Row 0 has ${nCol}, row ${r} has ${row.length}.`);
    }
    for (let c = 0; c < nCol; ++c) {
      const v = row[c] as unknown;
      if (typeof v === 'number') values[r * nCol + c] = v;
      else if (v === null || v === undefined) values[r * nCol + c] = NaN;
      else if (typeof v === 'boolean' || typeof v === 'bigint') values[r * nCol + c] = Number(v);
      else throw invalidData(`Row ${r} holds ${describe(v)} in column ${c}. Use records or \`{ columns }\` for text.`);
    }
  }
  const marker = Math.fround(missing);
  if (marker === marker) for (let i = 0; i < values.length; ++i) if (values[i] === marker) values[i] = NaN;
  return dense(values, rows.length, nCol);
}

function fromDense(input: DenseInput, o: ParseOptions): FeatureMatrix {
  const [nRow, nCol] = shapeOf(input.shape);
  requireList('`data`', input.data);
  if (input.data.length !== nRow * nCol) {
    throw invalidData(`The shape [${nRow}, ${nCol}] needs ${nRow * nCol} values, received ${input.data.length}.`);
  }
  return dense(toFloats(input.data, o, (i) => `Entry ${i} of \`data\``), nRow, nCol);
}

function fromSparse(input: SparseInput, o: ParseOptions): FeatureMatrix {
  const [nRow, nCol] = shapeOf(input.shape);
  const { format, indptr, indices, data: source } = input;
  for (const name of ['indptr', 'indices', 'data'] as const) requireList(`\`${name}\``, input[name]);
  if (format !== 'csr' && format !== 'csc') {
    throw invalidData(`The \`format\` of sparse data is "csr" for compressed rows or "csc" for compressed columns, received ${show(format)}.`);
  }
  const major = format === 'csr' ? nRow : nCol;
  if (indptr.length !== major + 1) throw invalidData(`\`indptr\` needs ${major + 1} entries, received ${indptr.length}.`);
  const data = toFloats(source, o, (i) => `Entry ${i} of \`data\``);
  if (indices.length !== data.length) {
    throw invalidData(`\`indices\` and \`data\` differ in length: ${indices.length} and ${data.length}.`);
  }
  if (indptr[0] !== 0 || indptr[major] !== data.length) throw invalidData('`indptr` starts at 0 and ends at the number of values.');
  for (let m = 0; m < major; ++m) {
    const end = indptr[m + 1]!;
    if (!Number.isInteger(end) || end > data.length) throw invalidData('`indptr` entries must be integer offsets into `data`.');
    if (end < indptr[m]!) throw invalidData('`indptr` must not decrease.');
  }
  const rowStart = new Float64Array(nRow + 1);
  if (format === 'csr') {
    const nnz = countPresent(data);
    const cols = new Uint32Array(nnz);
    // Sorting can change the values. Keep borrowed input intact.
    const values = nnz === data.length && data !== source ? data : new Float32Array(nnz);
    let at = 0;
    for (let r = 0; r < nRow; ++r) {
      let sorted = true;
      let last = -1;
      for (let j = indptr[r]!, end = indptr[r + 1]!; j < end; ++j) {
        const i = indices[j]!;
        if (!Number.isInteger(i) || i < 0 || i >= nCol) throw invalidData(`The index ${i} lies outside of the shape [${nRow}, ${nCol}].`);
        const v = data[j]!;
        if (v !== v) continue;
        if (i <= last) sorted = false;
        last = i;
        cols[at] = i;
        values[at++] = v;
      }
      if (!sorted) sortRow(r, rowStart[r]!, at, cols, values);
      rowStart[r + 1] = at;
    }
    return { kind: 'csr', nRow, nCol, nnz, indptr: rowStart, indices: cols, values };
  }

  // Transposing columns already puts each row in order.
  for (let j = 0; j < data.length; ++j) {
    const i = indices[j]!;
    if (!Number.isInteger(i) || i < 0 || i >= nRow) throw invalidData(`The index ${i} lies outside of the shape [${nRow}, ${nCol}].`);
    if (data[j] === data[j]) ++rowStart[i + 1]!;
  }
  for (let r = 0; r < nRow; ++r) rowStart[r + 1]! += rowStart[r]!;
  const nnz = rowStart[nRow]!;
  const cols = new Uint32Array(nnz);
  const values = new Float32Array(nnz);
  const next = rowStart.slice(0, nRow);
  for (let c = 0; c < nCol; ++c) {
    for (let j = indptr[c]!, end = indptr[c + 1]!; j < end; ++j) {
      if (data[j] !== data[j]) continue;
      const r = indices[j]!;
      const at = next[r]!++;
      if (at > rowStart[r]! && cols[at - 1] === c) throw invalidData(`Row ${r} lists column ${c} twice.`);
      cols[at] = c;
      values[at] = data[j]!;
    }
  }
  return { kind: 'csr', nRow, nCol, nnz: countPresent(values), indptr: rowStart, indices: cols, values };
}

/** Sort short rows in place. For long rows use a permutation to avoid quadratic work. */
function sortRow(r: number, b: number, e: number, cols: Uint32Array, values: Float32Array): void {
  if (e - b <= 32) {
    for (let j = b + 1; j < e; ++j) {
      const col = cols[j]!;
      const v = values[j]!;
      let i = j;
      while (i > b && cols[i - 1]! > col) {
        cols[i] = cols[i - 1]!;
        values[i] = values[i - 1]!;
        --i;
      }
      cols[i] = col;
      values[i] = v;
    }
  } else {
    const c = cols.slice(b, e);
    const v = values.slice(b, e);
    const order = argsortStable(c);
    for (let j = 0; j < order.length; ++j) {
      cols[b + j] = c[order[j]!]!;
      values[b + j] = v[order[j]!]!;
    }
  }
  for (let j = b + 1; j < e; ++j) {
    if (cols[j] === cols[j - 1]) throw invalidData(`Row ${r} lists column ${cols[j]} twice.`);
  }
}

// ---------------------------------------------------------------- named columns

interface NamedColumns {
  readonly nRow: number;
  readonly names: readonly string[];
  /** Values of a column. Typed arrays keep their type. */
  column(name: string): ArrayLike<unknown>;
}

/** Arrow and DataFusion expose decimal coefficients in the vector and the scale in the field. */
function decimalScale(type: unknown): number | undefined {
  let seen: Set<object> | undefined;
  while (isObject(type)) {
    const kind = type['kind'];
    if (typeof kind !== 'string') return;
    if (/^(?:decimal|Decimal(?:32|64|128|256))$/.test(kind)) {
      const scale = type['scale'];
      if (typeof scale !== 'number' || !Number.isSafeInteger(scale)) throw invalidData('Expected an integer Arrow decimal scale.');
      return scale;
    }
    if (kind !== 'Dictionary' && kind !== 'RunEndEncoded') return;
    seen ??= new Set();
    if (seen.has(type)) throw invalidData('Cyclic Arrow field type.');
    seen.add(type);
    const values = type['values'];
    type = kind === 'Dictionary' ? type['value'] : isObject(values) ? values['type'] : undefined;
  }
}

function namedColumns(input: ColumnsInput | RecordsInput | ArrowTableInput, complete = false): NamedColumns {
  if (Array.isArray(input)) {
    const rows = input as RecordsInput;
    const read = (n: string) => (r: RecordInput, i: number): unknown => {
      if (Object.hasOwn(r, n)) return r[n];
      if (complete) throw lacks(`Row ${i} lacks the feature ${JSON.stringify(n)}`);
      return undefined;
    };
    const names = new Set<string>();
    rows.forEach((r, i) => {
      const keys = isObject(r) && !isArray(r) ? Object.keys(r) : [];
      if (keys.length === 0 && notNamed(r) !== null) throw invalidData(`Row ${i} is ${describe(r)}. Records are objects with a value for every column.`);
      for (const k of keys) names.add(k);
    });
    return { nRow: rows.length, names: [...names], column: (n) => rows.map(read(n)) };
  }
  if ('schema' in input) {
    const table = input as ArrowTableInput;
    const fields: unknown = (table.schema as Partial<ArrowTableInput['schema']> | null)?.fields;
    if (!Array.isArray(fields) || typeof table.getChildAt !== 'function' || !Number.isSafeInteger(table.numRows) || table.numRows < 0 || table.numRows > 0xffffffff) {
      throw invalidData('An Arrow table has `numRows`, `schema.fields` and the method `getChildAt`.');
    }
    const names = Array.from(table.schema.fields, (f, i) => {
      if (typeof f?.name !== 'string') throw invalidData(`Field ${i} of the Arrow table has no name.`);
      return f.name;
    });
    const position = new Map(names.map((n, i) => [n, i]));
    if (position.size !== names.length) throw invalidData('Arrow field names must be unique.');
    return {
      nRow: table.numRows,
      names,
      column: (n) => {
        const index = position.get(n)!;
        const child = table.getChildAt(index);
        if (typeof child?.get !== 'function') throw invalidData(`The Arrow table has no values for the column "${n}".`);
        if (child.length !== undefined && child.length !== table.numRows) {
          throw invalidData(`Arrow column "${n}" has ${child.length} values, expected ${table.numRows}.`);
        }
        const scale = decimalScale(table.schema.fields[index]!.type);
        if (scale === undefined) return Array.from({ length: table.numRows }, (_, i) => child.get(i));
        return Array.from({ length: table.numRows }, (_, i) => {
          const value = child.get(i);
          if (value === null || value === undefined) return value;
          if (typeof value !== 'bigint' && !Number.isSafeInteger(value)) throw invalidData(`Expected an integer decimal coefficient in "${n}".`);
          return Number(`${value}e${-scale}`);
        });
      },
    };
  }
  const { columns } = input as ColumnsInput;
  if (notNamed(columns) !== null) throw invalidData(`\`columns\` is an object with an array for every column, received ${notNamed(columns)}.`);
  for (const [name, v] of Object.entries(columns)) requireList(`The column "${name}"`, v);
  const names = Object.keys(columns);
  const nRow = names.length === 0 ? 0 : columns[names[0]!]!.length;
  for (const n of names) {
    if (columns[n]!.length !== nRow) {
      throw invalidData(`Columns need the same length. "${names[0]}" has ${nRow} values, "${n}" has ${columns[n]!.length}.`);
    }
  }
  return { nRow, names, column: (n) => columns[n]! };
}

function lacks(what: string): XGBoostError {
  return new XGBoostError('ERR_FEATURE_MISMATCH', `${what}. Set missing values to \`null\`.`);
}

/** Rejects data without some of its columns. */
export function checkPresent(names: readonly string[], present: Iterable<string>): void {
  const all = new Set(present);
  const lacking = names.filter((n) => !all.has(n));
  if (lacking.length === 0) return;
  const shown = lacking.slice(0, 10).map((n) => JSON.stringify(n)).join(', ');
  const more = lacking.length > 10 ? ` and ${lacking.length - 10} more` : '';
  throw lacks(`The data lacks the features ${shown}${more}`);
}

/** Rejects types for columns that are not there. */
export function checkTypeNames(types: ParseOptions['types'], present: readonly string[]): void {
  if (types === null || Array.isArray(types)) return;
  const keys = Object.keys(types);
  const columns = keys.length > 1 ? new Set(present) : null;
  const unknown = keys.find((n) => !(columns?.has(n) ?? present.includes(n)));
  if (unknown !== undefined) throw invalidData(`\`featureTypes\` names the unknown column "${unknown}".${suggestion(unknown, present)}`);
}

/** With `open` the input may lack some of the columns, whose values are missing then. */
function parseNamed(input: NamedColumns, o: ParseOptions, open: boolean): ParsedMatrix {
  const names = o.names ?? input.names;
  if (names.length === 0 && input.names.length > 0) throw invalidData('`featureNames` is empty. It lists the columns to use.');
  if (!open && names !== input.names) checkPresent(names, input.names);
  const { nRow } = input;
  const nCol = names.length;
  const declared = typesOf(o.types, names, nCol);
  if (!open) checkTypeNames(o.types, input.names);
  const values = new Float32Array(nRow * nCol);
  const types: FeatureType[] = [];
  const categories: (string[] | number[] | null)[] = [];
  for (let f = 0; f < nCol; ++f) {
    const column = readColumn(names[f]!, input.column(names[f]!), declared?.[f], o);
    types.push(column.type);
    categories.push(column.categories);
    for (let r = 0; r < nRow; ++r) values[r * nCol + f] = column.values[r]!;
  }
  return {
    matrix: dense(values, nRow, nCol),
    names: names.slice(),
    types,
    categories: categories.some((c) => c !== null) ? Categories.from(categories, names, o.lenient === true) : Categories.none,
  };
}

interface Column {
  values: Float32Array;
  type: FeatureType;
  categories: string[] | number[] | null;
}

function readColumn(name: string, source: ArrayLike<unknown>, declared: FeatureType | undefined, o: ParseOptions): Column {
  const n = source.length;
  const values = new Float32Array(n);
  const marker = Math.fround(o.missing);
  let text = 0;
  let numbers = 0;
  let booleans = 0;
  for (let i = 0; i < n; ++i) {
    const v = source[i];
    if (typeof v === 'number') {
      values[i] = v;
      if (values[i] === marker) values[i] = NaN;
      if (values[i] === values[i]) ++numbers;
    } else if (v === null || v === undefined) values[i] = NaN;
    else if (typeof v === 'string') ++text;
    else if (typeof v === 'boolean') {
      values[i] = v ? 1 : 0;
      if (values[i] === marker) values[i] = NaN;
      ++booleans;
    } else if (typeof v === 'bigint') {
      values[i] = Number(v);
      if (values[i] === marker) values[i] = NaN;
      else ++numbers;
    } else throw invalidData(`Column "${name}" holds ${describe(v)}. Use numbers, strings, booleans or null.`);
  }
  if (text === 0) {
    if (declared === 'c' && o.rawCodes !== true) return encodeIntegers(name, source, values);
    return { values, type: declared ?? numericType(source, numbers, booleans), categories: null };
  }
  if (numbers + booleans > 0) throw invalidData(`Column "${name}" mixes strings with other values.`);
  if (declared !== undefined && declared !== 'c') {
    const first = Array.from(source).find((v) => typeof v === 'string');
    throw invalidData(
      `Column "${name}" has the type "${declared}" and holds the text ${JSON.stringify(first)}. Pass numbers, or train with the type "c" for categories.`,
    );
  }
  const distinct = [...new Set(Array.from(source, (v) => v as string | null | undefined).filter((v) => typeof v === 'string'))].sort(byCodePoint);
  if (declared === undefined && o.partial !== true) warnOfNumbers(name, distinct);
  const code = new Map(distinct.map((v, i) => [v, i]));
  for (let i = 0; i < n; ++i) values[i] = typeof source[i] === 'string' ? code.get(source[i] as string)! : NaN;
  return { values, type: 'c', categories: distinct };
}

/** Tells about text such as "0.5", where blank entries may stand between the numbers. */
export function warnOfNumbers(name: string, texts: readonly string[]): void {
  const filled = texts.filter((t) => t.trim() !== '');
  if (filled.length === 0 || !filled.every((t) => Number.isFinite(Number(t)))) return;
  warn(
    `Column "${name}" holds numbers as text and becomes categorical. Convert the text with \`Number\`, or give the column the feature type "c" to keep the categories.`,
  );
}

function describe(v: unknown): string {
  if (v === null || v === undefined) return String(v);
  if (typeof v === 'string') return `the text ${JSON.stringify(v)}`;
  if (typeof v === 'number') return `the number ${v}`;
  return v instanceof Date ? 'a date' : isObject(v) ? (notNamed(v) ?? 'an object') : `a value of type ${typeof v}`;
}

function numericType(source: ArrayLike<unknown>, numbers: number, booleans: number): FeatureType {
  if (booleans > 0 && numbers === 0) return 'i';
  return ArrayBuffer.isView(source) && !(source instanceof Float32Array) && !(source instanceof Float64Array) ? 'int' : 'float';
}

/** Replaces integers by their position among the distinct values of the column. */
function encodeIntegers(name: string, source: ArrayLike<unknown>, values: Float32Array): Column {
  const read = (i: number): number => (values[i] !== values[i] ? NaN : Number(source[i]));
  const seen = new Set<number>();
  for (let i = 0; i < values.length; ++i) {
    const v = read(i);
    if (v !== v) continue;
    if (!Number.isSafeInteger(v)) throw invalidData(`Categories are strings or integers. Column "${name}" contains ${v}.`);
    seen.add(v);
  }
  const distinct = [...seen].sort((a, b) => a - b);
  const code = new Map(distinct.map((v, i) => [v, i]));
  const codes = values.map((_, i) => code.get(read(i)) ?? NaN);
  return { values: codes, type: 'c', categories: distinct };
}

/** Orders strings by code point, as Python does. */
export function byCodePoint(a: string, b: string): number {
  const x = a[Symbol.iterator]();
  const y = b[Symbol.iterator]();
  for (;;) {
    const p = x.next();
    const q = y.next();
    if (p.done === true || q.done === true) return Number(q.done === true) - Number(p.done === true) || 0;
    if (p.value !== q.value) return p.value.codePointAt(0)! - q.value.codePointAt(0)!;
  }
}
