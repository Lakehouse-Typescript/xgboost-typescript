/** Tables that come in batches, which are read several times so that they never have to be there all at once. */
import { BinnedMatrix } from '../data/binned.ts';
import { Categories } from '../data/categories.ts';
import { expandWeights, extendCuts, findHighest, findNegativeZeros, joinCuts, Sketcher, type Cuts } from '../data/cuts.ts';
import { columnSizes, recodeMatrix, type FeatureMatrix, type Shape } from '../data/matrix.ts';
import { QuantizedMatrix } from '../data/quantized.ts';
import { invalidData, show, XGBoostError } from '../errors.ts';
import type { FeatureType } from '../tree/dump.ts';
import { INFO_OPTIONS, InfoStack, NO_INFO, readInfo, type Info, type MetaInfo } from './info.ts';
import {
  byCodePoint,
  checkPresent,
  checkTypeNames,
  columnNames,
  countColumns,
  countRows,
  isNamed,
  markCategorical,
  parseMatrix,
  warnOfNumbers,
  type MatrixInput,
  type ParseOptions,
} from './input.ts';
import { checkOptions, type Kind } from './objects.ts';

/** Some rows of a larger table with their labels, weights and so on. */
export interface DataBatch extends Omit<MetaInfo, 'featureWeights'> {
  /** Values of the rows in any shape that a {@link DMatrix} takes. */
  data: MatrixInput;
}

/** Batches from an array, a generator, or an asynchronous source such as a file or a database. */
export type DataBatches = Iterable<DataBatch | Promise<DataBatch>> | AsyncIterable<DataBatch>;

/** Batches, or a function that starts to read them. */
export type BatchSource = DataBatches | (() => DataBatches | Promise<DataBatches>);

const { featureWeights: _, ...BY_ROW } = INFO_OPTIONS;
const BATCH_OPTIONS: Readonly<Record<keyof DataBatch, Kind>> = { data: true, ...BY_ROW };

/** What is the same for all rows. */
export interface Columns {
  /** Number of columns. */
  readonly count: number;
  readonly names: readonly string[] | null;
  readonly types: readonly FeatureType[] | null;
  readonly categories: Categories;
}

const mismatch = (message: string): XGBoostError => new XGBoostError('ERR_FEATURE_MISMATCH', message);

/** Reads rows whose columns are known. */
export function readKnown(data: MatrixInput, o: ParseOptions, { count, names, types, categories }: Columns): FeatureMatrix {
  if (names === null && isNamed(data)) throw mismatch('The data has names for its columns, the training data has none.');
  const own = isNamed(data) ? count : (countColumns(data) ?? count);
  if (own !== count) throw mismatch(`Expected ${count} columns, received ${own}.`);
  const parsed = parseMatrix(data, { ...o, names, types });
  if (categories.columns.length === 0 || parsed.categories.columns.length === 0) return parsed.matrix;
  const maps = categories.mappingFrom(parsed.categories);
  return maps === null ? parsed.matrix : recodeMatrix(parsed.matrix, maps);
}

/** Types and categories of a column over all batches. */
class Column {
  readonly name: string;
  type: FeatureType | null = null;
  private readonly values = new Set<string | number>();

  constructor(name: string) {
    this.name = name;
  }

  add(type: FeatureType, categories: readonly (string | number)[] | null): void {
    const [known] = this.values;
    const mixed = categories !== null && known !== undefined && typeof known !== typeof categories[0];
    this.type ??= type;
    if (mixed || (this.type !== type && (this.type === 'c' || type === 'c'))) {
      throw invalidData(`Column "${this.name}" mixes strings with other values.`);
    }
    if (this.type !== type) this.type = 'float';
    for (const v of categories ?? []) this.values.add(v);
  }

  /** All categories in the order of their codes. */
  categories(): string[] | number[] {
    const all = [...this.values];
    return typeof all[0] === 'number' ? (all as number[]).sort((a, b) => a - b) : (all as string[]).sort(byCodePoint);
  }
}

/** Finds out about the columns of batches one after the other. */
class Survey {
  private readonly o: ParseOptions;
  private names: readonly string[] | null;
  private types: readonly FeatureType[] | null = null;
  private named = false;
  private readonly columns: Column[] = [];

  constructor(o: ParseOptions) {
    this.o = o;
    this.names = o.names;
  }

  read(data: MatrixInput): FeatureMatrix {
    const { columns } = this;
    const first = columns.length === 0;
    const named = isNamed(data);
    if (first) this.named = named;
    if (named !== this.named) throw invalidData(`It has ${named ? '' : 'no '}names for its columns, unlike the batches before.`);
    if (named && this.o.names === null) this.addNames(columnNames(data), first || Array.isArray(data));
    const { matrix, names, types, categories } = parseMatrix(data, { ...this.o, names: this.names });
    const { nCol } = matrix;
    if (!first && !named && nCol !== columns.length) throw invalidData(`It has ${nCol} columns, the batches before have ${columns.length}.`);
    for (let f = columns.length; f < nCol; ++f) columns.push(new Column(names?.[f] ?? String(f)));
    this.types = types;
    if (named) {
      const lists = categories.list();
      // Without a value the type is a guess.
      columnSizes(matrix).forEach((n, f) => n > 0 && columns[f]!.add(types![f]!, lists?.[f] ?? null));
    }
    return matrix;
  }

  private addNames(own: readonly string[], open: boolean): void {
    const known = new Set(this.names);
    const more = own.filter((n) => !known.has(n));
    if (more.length > 0 && !open) throw invalidData(`It has the column "${more[0]}", which the batches before lack.`);
    this.names = [...known, ...more];
  }

  /** What all batches have in common. */
  finish(): Columns {
    const { names, types: last, columns, o } = this;
    const count = columns.length;
    if (!this.named) return { count, names, types: last, categories: Categories.none };
    checkTypeNames(o.types, names!);
    const types = columns.map((c, f) => c.type ?? last![f]!);
    const lists = columns.map((c, f) => (types[f] === 'c' ? c.categories() : null));
    lists.forEach((list, f) => {
      const { name } = columns[f]!;
      const declared = o.types !== null && (Array.isArray(o.types) || Object.hasOwn(o.types, name));
      if (!declared && list !== null) warnOfNumbers(name, list as string[]);
    });
    const categories = lists.some((l) => l !== null) ? Categories.from(lists, names!, o.lenient === true) : Categories.none;
    return { count, names, types, categories };
  }
}

function mix(h: number, bits: number): number {
  h = Math.imul(h ^ bits, 0x9e3779b1);
  return h ^ (h >>> 15);
}

/** A number that tells other values and other orders apart. All kinds of `NaN` are the same. */
function fingerprint(arrays: readonly (ArrayLike<number> | null)[]): number {
  let h = 0;
  for (const a of arrays) {
    h = mix(h, a === null ? -1 : a.length);
    if (a instanceof Float32Array) {
      const bits = new Int32Array(a.buffer, a.byteOffset, a.length);
      for (let i = 0; i < a.length; ++i) h = mix(h, a[i]! === a[i]! ? bits[i]! : -1);
    } else if (a !== null) for (let i = 0; i < a.length; ++i) h = mix(h, a[i]!);
  }
  return h;
}

const markInfo = (i: Info): number =>
  fingerprint([i.labels?.values ?? null, i.weights, i.baseMargin?.values ?? null, i.groupPtr, i.labelLowerBound, i.labelUpperBound]);
const markValues = (m: FeatureMatrix): number => fingerprint(m.kind === 'dense' ? [m.values] : [m.indptr, m.indices, m.values]);

/** How to tell whether a batch is still the same. */
interface Seen {
  readonly size: string;
  readonly info: number;
  /** Null as long as the columns are not all known. */
  values: number | null;
}

/** A batch that has been read. */
interface Part {
  readonly matrix: FeatureMatrix;
  readonly info: Info;
  readonly qid: MetaInfo['qid'];
  /** Number of rows in the batches before. */
  readonly begin: number;
}

/** What the source has to be, or an error. */
function iterable(source: unknown): DataBatches {
  if (typeof source === 'object' && source !== null && (Symbol.iterator in source || Symbol.asyncIterator in source)) return source as DataBatches;
  throw invalidData(`Batches come from an array or from a function that returns a generator, received ${show(source)}.`);
}

/** Reads batches again and again. */
class Batches {
  private readonly start: () => unknown;
  /** All batches with rows, known after the first reading. */
  private readonly seen: Seen[] = [];
  private known = false;

  constructor(source: BatchSource) {
    this.start = typeof source === 'function' ? source : () => source;
    if (typeof source !== 'function' && 'next' in iterable(source)) {
      throw invalidData('A generator gives its batches once, and they are read several times. Pass a function that starts it anew: `() => batches()`.');
    }
  }

  /** Reads all batches that have rows and passes them on. With `final` columns the values have to be the same every time. */
  async each(final: boolean, read: (data: MatrixInput) => FeatureMatrix, use: (part: Part) => void): Promise<void> {
    const { seen } = this;
    let place = 0;
    let count = 0;
    let begin = 0;
    for await (const batch of iterable(await this.start())) {
      try {
        if (typeof batch !== 'object' || batch === null || Array.isArray(batch)) {
          throw invalidData(`A batch is an object such as \`{ data, label }\`, received ${show(batch)}.`);
        }
        const { data, ...rest } = checkOptions('batch', batch, BATCH_OPTIONS);
        if (countRows(data) !== 0) {
          const matrix = read(data);
          const info = readInfo(rest, NO_INFO, { numRows: matrix.nRow, numCols: matrix.nCol });
          this.compare(count++, { size: `${matrix.nRow} rows with ${matrix.nnz} values`, info: markInfo(info), values: final ? markValues(matrix) : null });
          use({ matrix, info, qid: rest.qid, begin });
          begin += matrix.nRow;
        }
      } catch (e) {
        if (!(e instanceof XGBoostError)) throw e;
        throw new XGBoostError(e.code, `Batch ${place}: ${e.message}`, { cause: e.cause });
      }
      ++place;
    }
    if (count < seen.length) {
      throw invalidData(`${count} of ${seen.length} batches came at the second time. They are read several times, so pass a function that starts anew: \`() => batches()\`.`);
    }
    if (count === 0) throw invalidData('The batches have no rows.');
    this.known = true;
  }

  private compare(i: number, now: Seen): void {
    const before = this.seen[i];
    if (before === undefined && !this.known) {
      this.seen.push(now);
      return;
    }
    const rule = 'Batches have to be the same every time, with their rows in the same order.';
    if (before?.size !== now.size) throw invalidData(`It has ${now.size} now and had ${before?.size ?? 'no rows'} before. ${rule}`);
    before.values ??= now.values;
    if (before.values !== now.values) throw invalidData(`It has other values than before. ${rule}`);
    if (before.info !== now.info) throw invalidData(`It has another \`label\`, \`weight\` or the like than before. ${rule}`);
  }
}

/** Reads all batches into bins, those of `known` columns with the given cuts. */
export async function quantizeBatches(
  source: BatchSource,
  o: ParseOptions,
  maxBin: number,
  known: (Columns & { readonly cuts: Cuts }) | null,
  featureWeights: MetaInfo['featureWeights'],
): Promise<Columns & { readonly matrix: QuantizedMatrix; readonly info: Info }> {
  const batches = new Batches(source);
  const survey = new Survey(o);
  const infos = new InfoStack();
  const highest = new Float64Array(known?.count ?? 0).fill(-Infinity);
  const sizes: number[] = [];
  const zeros: number[] = [];
  const names = new Set<string>();
  let numRows = 0;
  const first = (data: MatrixInput) => {
    if (isNamed(data)) for (const name of columnNames(data)) names.add(name);
    return known === null ? survey.read(data) : readKnown(data, o, known);
  };
  await batches.each(known !== null, first, ({ matrix, info, qid }) => {
    const { nRow, nCol, values } = matrix;
    infos.add(info, qid);
    columnSizes(matrix).forEach((n, f) => (sizes[f] = (sizes[f] ?? 0) + n));
    if (known !== null) findHighest(matrix, markCategorical(known.types), highest);
    else {
      const own = new Uint8Array(nCol);
      findNegativeZeros(matrix, 0, values.length, own);
      own.forEach((z, f) => (zeros[f] = (zeros[f] ?? 0) | z));
    }
    numRows += nRow;
  });
  const columns = known ?? survey.finish();
  if (names.size > 0) checkPresent(columns.names!, names);
  const again = (data: MatrixInput) => readKnown(data, o, columns);
  const { count: numCols } = columns;
  const info = readInfo({ featureWeights }, infos.finish(), { numRows, numCols });
  const shape: Shape = { nRow: numRows, nCol: numCols, nnz: sizes.reduce((a, b) => a + b, 0), sizes: Float64Array.from(sizes) };
  const isCat = markCategorical(columns.types);
  let cuts: Cuts;
  if (known !== null) cuts = extendCuts(known.cuts, isCat, highest);
  else {
    const weights = expandWeights(info, numRows);
    const plan = { isCat, weighted: weights !== null, maxBins: maxBin, sizes: shape.sizes, signedZero: Uint8Array.from(zeros) };
    const sketcher = new Sketcher(plan, 0, numCols);
    await batches.each(true, again, ({ matrix, begin }) => sketcher.push(matrix, weights?.subarray(begin) ?? null));
    cuts = joinCuts(sketcher.finish());
  }
  const bins = new BinnedMatrix(shape, cuts, isCat, true);
  await batches.each(true, again, ({ matrix }) => void bins.push(matrix));
  return { ...columns, matrix: new QuantizedMatrix(bins, maxBin), info };
}
