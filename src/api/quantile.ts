/** Data that keeps bins in place of values. */
import { expandWeights, type Cuts } from '../data/cuts.ts';
import { Dataset } from '../data/dataset.ts';
import { invalidParam, show, XGBoostError } from '../errors.ts';
import { reliably, withThreads } from '../threads/pool.ts';
import { quantizeBatches, readKnown, type BatchSource, type Columns } from './batches.ts';
import { datasetOf, DMatrix, DMATRIX_OPTIONS, fill, isLenient, NO_DATA, sliceInto, type DMatrixOptions } from './dmatrix.ts';
import { NO_INFO, readInfo, type MetaInfo } from './info.ts';
import { checkList, checkTypeNames, markCategorical, parseMatrix, typesOf, type MatrixInput, type ParseOptions } from './input.ts';
import { checkCount, checkOptions, type Kind } from './objects.ts';

/** Options of {@link QuantileDMatrix.fromBatches}. */
export interface BatchesOptions
  extends Pick<DMatrixOptions, 'missing' | 'featureNames' | 'featureTypes' | 'unknownCategories'>,
    Pick<MetaInfo, 'featureWeights'> {
  /** Most bins of a column, the same number as `maxBin` of the parameters. Default 256, or that of `ref`. */
  maxBin?: number | undefined;
  /**
   * The training data, for data to validate with. It then has the same bins, column names and categories, so the
   * scores are those of the values themselves.
   */
  ref?: DMatrix | null | undefined;
}

/** Options of {@link QuantileDMatrix}. */
export interface QuantileDMatrixOptions extends DMatrixOptions, BatchesOptions {
  /** Number of threads that look for the bins, like `nthread` of the parameters. */
  nthread?: number | undefined;
}

const { missing, featureNames, featureTypes, unknownCategories, featureWeights } = DMATRIX_OPTIONS;
const BATCHES: Readonly<Record<keyof BatchesOptions, Kind>> = {
  missing, featureNames, featureTypes, unknownCategories, featureWeights,
  maxBin: true,
  ref: true,
};
const OPTIONS: Readonly<Record<keyof QuantileDMatrixOptions, Kind>> = { ...DMATRIX_OPTIONS, ...BATCHES, nthread: true };

const MAX_BIN = 256;

interface Plan {
  readonly maxBin: number;
  readonly parse: ParseOptions;
  readonly known: (Columns & { readonly cuts: Cuts }) | null;
}

/** Reads the options that say what the bins and columns are. */
function planOf(o: BatchesOptions, nthread = 0): Plan {
  const ref = o.ref ?? null;
  if (ref !== null && !(ref instanceof DMatrix)) throw invalidParam('`ref` is the `DMatrix` or `QuantileDMatrix` of the training data.');
  checkCount('maxBin', o.maxBin, 2);
  const theirs = ref === null ? null : datasetOf(ref);
  const maxBin = o.maxBin ?? theirs?.maxBin ?? MAX_BIN;
  const parse: ParseOptions = {
    missing: o.missing ?? NaN,
    names: o.featureNames ?? null,
    types: o.featureTypes ?? null,
    lenient: isLenient(o.unknownCategories ?? undefined),
  };
  if (ref === null || theirs === null) return { maxBin, parse, known: null };
  const { featureNames: names, featureTypes: types } = ref;
  checkAlike(o, ref);
  const { categories } = theirs;
  const known = { count: ref.numCols, names, types, categories, cuts: withThreads(nthread, () => reliably(() => theirs.cuts(maxBin))) };
  return { maxBin, parse: { ...parse, rawCodes: categories.columns.length === 0 }, known };
}

/** Names and types may be there again, as long as they are the same. */
function checkAlike(o: BatchesOptions, { featureNames: names, featureTypes: types, numCols }: DMatrix): void {
  const own = o.featureNames ?? null;
  if (own !== null) {
    checkList('names', own);
    if (own.length !== names?.length || own.some((n, f) => n !== names[f])) {
      throw new XGBoostError('ERR_FEATURE_MISMATCH', `\`featureNames\` and \`ref\` differ. \`ref\` has ${names === null ? 'no names' : `the names ${names.slice(0, 10).join(', ')}`}.`);
    }
  }
  const given = o.featureTypes ?? null;
  const declared = typesOf(given, names, numCols);
  checkTypeNames(given, names ?? []);
  declared?.forEach((type, f) => {
    if (type === undefined || (type === 'c') === (types?.[f] === 'c')) return;
    throw new XGBoostError('ERR_FEATURE_MISMATCH', `\`featureTypes\` and \`ref\` differ. Column ${names?.[f] ?? f} holds ${types?.[f] === 'c' ? 'categories' : 'numbers'} in \`ref\`.`);
  });
}

/**
 * Data for the `hist` tree method with one or two bytes per value in place of four, and half of the bytes of sparse
 * data. It sorts the values into bins right away and keeps these in their place. The models are the same as with a
 * {@link DMatrix}.
 *
 * Weights count for the boundaries of the bins, so pass them here and not later with {@link DMatrix.set}. Rows with
 * the weight 0 take the nearest bins of the others.
 *
 * {@link QuantileDMatrix.fromBatches} reads tables that are larger than the memory.
 *
 * @example
 * ```ts
 * const dtrain = new QuantileDMatrix(x, { label: y });
 * const dvalid = new QuantileDMatrix(xValid, { label: yValid, ref: dtrain });
 * const { booster } = train({ maxDepth: 6 }, dtrain, { numBoostRound: 200, evals: { valid: dvalid } });
 * ```
 */
export class QuantileDMatrix extends DMatrix {
  constructor(data: MatrixInput, options: QuantileDMatrixOptions = {}) {
    super(NO_DATA);
    const o = checkOptions('QuantileDMatrix', options, OPTIONS);
    const nthread = o.nthread ?? 0;
    if (!Number.isInteger(nthread)) throw invalidParam(`\`nthread\` expects an integer, received ${show(nthread)}.`);
    const { maxBin, parse, known } = planOf(o, nthread);
    const { matrix, ...columns } = known === null
      ? parseMatrix(data, { ...parse, borrow: true })
      : { ...known, matrix: readKnown(data, { ...parse, borrow: true }, known) };
    const { nRow: numRows, nCol: numCols } = matrix;
    const info = readInfo(o, NO_INFO, { numRows, numCols });
    const values = new Dataset(matrix);
    values.isCat = markCategorical(columns.types);
    values.weights = expandWeights(info, numRows);
    const bins = withThreads(nthread, () => reliably(() => values.quantize(maxBin, known?.cuts ?? null)));
    fill(this, { ...columns, matrix: bins }, info);
  }

  /**
   * Reads a table in batches, each of them three times, or twice with `ref`. They have to be the same every time,
   * with their rows in the same order. Only one batch is in memory at a time, besides the bins and the information
   * about the rows. A query of `qid` may go on in the next batch.
   *
   * @param batches a function that starts to read the batches, or an array of them
   *
   * @example
   * ```ts
   * async function* read() {
   *   for (const file of files) {
   *     const { x, y } = JSON.parse(await readFile(file, 'utf8'));
   *     yield { data: x, label: y };
   *   }
   * }
   * const dtrain = await QuantileDMatrix.fromBatches(read);
   * ```
   */
  static async fromBatches(batches: BatchSource, options: BatchesOptions = {}): Promise<QuantileDMatrix> {
    const o = checkOptions('fromBatches', options, BATCHES);
    const { maxBin, parse, known } = planOf(o);
    const { info, ...content } = await quantizeBatches(batches, { ...parse, partial: true, borrow: true }, maxBin, known, o.featureWeights);
    const out = new QuantileDMatrix(NO_DATA);
    fill(out, content, info);
    return out;
  }

  /** New matrix with the given rows in the given order, like {@link DMatrix.slice}. It has the same bins. */
  override slice(rows: ArrayLike<number>): QuantileDMatrix {
    return sliceInto(this, rows, new QuantileDMatrix(NO_DATA));
  }

  /** Most bins of a column. */
  get maxBin(): number {
    return datasetOf(this).maxBin ?? MAX_BIN;
  }
}
