/** Public container of training and evaluation data. */
import type { Categories } from '../data/categories.ts';
import { Dataset } from '../data/dataset.ts';
import { recodeMatrix, sliceMatrix, type FeatureMatrix } from '../data/matrix.ts';
import { QuantizedMatrix } from '../data/quantized.ts';
import { invalidData, invalidParam, show } from '../errors.ts';
import type { FeatureType } from '../tree/dump.ts';
import { arrowColumns, arrowInfo, type ArrowTableInput } from './arrow.ts';
import { INFO_OPTIONS, NO_INFO, readInfo, sliceInfo, type Info, type MetaInfo } from './info.ts';
import { checkFeatureNames, checkPresent, markCategorical, parseMatrix, requireList, type DenseInput, type MatrixInput, type ParseOptions, type ParsedMatrix } from './input.ts';
import { checkOptions, type Kind } from './objects.ts';

/** Options of {@link DMatrix}. */
export interface DMatrixOptions extends MetaInfo {
  /** Value that marks a missing entry besides `NaN`, `null` and `undefined`. */
  missing?: number | undefined;
  /**
   * Names of the columns. Records, named columns and Arrow tables bring their own, here you pick some of
   * them and their order.
   *
   * @example
   * ```ts
   * new DMatrix(rows, { featureNames: ['age', 'city'], label: rows.map((r) => r.answer) });
   * ```
   */
  featureNames?: readonly string[] | null | undefined;
  /**
   * Types of the columns, by position or by name: `float` or `q` for numbers, `int`, `i` for yes/no
   * and `c` for categories. String columns are always categories. For numeric rows and dense or
   * sparse arrays, supply `featureNames` to use a type map. Unlisted columns default to `float`.
   */
  featureTypes?: readonly FeatureType[] | Readonly<Record<string, FeatureType>> | null | undefined;
  /** What categories mean that a model has not seen in training: an `error` (default) or a `missing` value. */
  unknownCategories?: UnknownCategories | undefined;
}

/** Options for {@link DMatrix.fromArrow}. */
export interface ArrowDMatrixOptions extends Pick<DMatrixOptions, 'missing' | 'featureTypes' | 'unknownCategories'> {
  /** Feature columns in model order. Defaults to schema order, omitting the label and weight columns. */
  features?: readonly string[] | undefined;
  /** Name of the column with one target per row. */
  label?: string | undefined;
  /** Name of the column with one weight per row. */
  weight?: string | undefined;
}

const ARROW_OPTIONS: Readonly<Record<keyof ArrowDMatrixOptions, Kind>> = {
  features: true,
  label: 'string',
  weight: 'string',
  missing: true,
  featureTypes: true,
  unknownCategories: true,
};

/** Treatment of categories that are absent from the training data. */
export type UnknownCategories = 'error' | 'missing';

/** @internal */
export const DMATRIX_OPTIONS: Readonly<Record<keyof DMatrixOptions, Kind>> = {
  ...INFO_OPTIONS,
  missing: true,
  featureNames: true,
  featureTypes: true,
  unknownCategories: true,
};
/** @internal */
export const NO_DATA: DenseInput = { data: [], shape: [0, 0] };

/** Values or bins with names, types and categories of the columns. */
type Content = Omit<ParsedMatrix, 'matrix'> & { readonly matrix: FeatureMatrix | QuantizedMatrix };

// Access for the rest of the package, set by the class itself.

/** Internal form of the data with its metadata. Changes whenever the metadata changes. */
export let datasetOf: (d: DMatrix) => Dataset;
/** Reads data for predictions with names, types and codes as the model has them. */
export let matrixForModel: (data: MatrixInput, options: ParseOptions) => DMatrix;
/** Replaces all of the content. */
export let fill: (d: DMatrix, content: Readonly<Content>, info: Info) => void;
/** Puts the given rows into `out`. */
export let sliceInto: <T extends DMatrix>(d: DMatrix, rows: ArrayLike<number>, out: T) => T;
/** Lets the next reader of labels, weights and so on have copies that nobody has changed. */
export let forgetCopies: (d: DMatrix) => void;
/** Same data with the category codes of a model. */
export let alignCategories: (d: DMatrix, model: Categories) => DMatrix;

/** Reads the option {@link DMatrixOptions.unknownCategories}. */
export function isLenient(choice: UnknownCategories = 'error'): boolean {
  if (choice !== 'error' && choice !== 'missing') {
    throw invalidParam(`\`unknownCategories\` is "error" or "missing", received ${show(choice)}.`);
  }
  return choice === 'missing';
}

/**
 * Feature values together with labels, weights and other information about the rows.
 *
 * Accepts rows of numbers, records, named columns, dense and sparse arrays and Arrow tables.
 * String columns become categorical features. `NaN`, `null` and `undefined` are missing values, for
 * which training learns the best direction at every split.
 *
 * @example
 * ```ts
 * const dtrain = new DMatrix([[1, 20], [0, 35], [1, null]], { label: [0, 1, 1] });
 *
 * const named = new DMatrix(
 *   { columns: { age: [31, 45, 22], city: ['Hue', 'Hanoi', 'Hue'] } },
 *   { label: [0, 1, 0], weight: [1, 2, 1] },
 * );
 * ```
 */
export class DMatrix {
  #info: Info = NO_INFO;
  /** Copies handed out by the getters, kept so that reading them in a loop stays cheap. */
  #copies = new WeakMap<Float32Array, Float32Array>();
  #dataset: Dataset;
  #names: readonly string[] | null;
  #types: readonly FeatureType[] | null;

  static {
    datasetOf = (d) => d.#dataset;
    fill = (d, content, info) => d.#fill(content, info);
    sliceInto = (d, rows, out) => {
      requireList('The first argument of `slice`', rows);
      const { numRows } = d;
      const idx = Uint32Array.from(rows, (r) => {
        if (!Number.isInteger(r) || r < 0 || r >= numRows) throw invalidData(`Row ${show(r)} lies outside of the ${numRows} rows.`);
        return r;
      });
      const data = d.#data;
      const matrix = data.kind === 'bins' ? data.slice(idx) : sliceMatrix(data, idx);
      out.#fill({ matrix, names: d.#names, types: d.#types, categories: d.#dataset.categories }, sliceInfo(d.#info, idx));
      return out;
    };
    forgetCopies = (d) => void (d.#copies = new WeakMap());
    matrixForModel = (data, options) => {
      const out = new DMatrix(NO_DATA);
      out.#fill(parseMatrix(data, options), NO_INFO);
      return out;
    };
    alignCategories = (d, model) => {
      const own = d.#dataset.categories;
      if (own === model || own.columns.length === 0 || model.columns.length === 0) return d;
      const maps = model.mappingFrom(own);
      const data = d.#data;
      const matrix = maps === null ? data : data.kind === 'bins' ? data.recode(maps) : recodeMatrix(data, maps);
      const out = new DMatrix(NO_DATA);
      out.#fill({ matrix, names: d.#names, types: d.#types, categories: model }, d.#info);
      return out;
    };
  }

  /**
   * Reads selected columns from an Arrow table or record batch, including its labels and weights.
   *
   * @example
   * ```ts
   * const train = DMatrix.fromArrow(table, { features: ['age', 'city'], label: 'price' });
   * ```
   */
  static fromArrow<T extends DMatrix>(
    this: new (data: MatrixInput, options: DMatrixOptions) => T,
    table: ArrowTableInput,
    options: ArrowDMatrixOptions = {},
  ): T {
    const { features, label, weight, missing, featureTypes, unknownCategories } = checkOptions('DMatrix.fromArrow', options, ARROW_OPTIONS);
    const { names, column } = arrowColumns(table);
    const selected = features ?? names.filter((n) => n !== label && n !== weight);
    checkFeatureNames(selected);
    if (selected.length === 0) throw invalidData('Select at least one feature from the Arrow table.');
    checkPresent(selected, names);
    if (label !== undefined && label === weight) throw invalidData('Choose separate Arrow columns for label and weight.');
    for (const [role, name] of [['label', label], ['weight', weight]] as const) {
      if (name === undefined) continue;
      if (!names.includes(name)) throw invalidData(`Unknown Arrow ${role} column "${name}".`);
      if (selected.includes(name)) throw invalidData(`Arrow ${role} column "${name}" is also selected as a feature.`);
    }
    return new this(table, {
      featureNames: selected,
      featureTypes,
      unknownCategories,
      missing,
      label: label === undefined ? undefined : arrowInfo(column(label), label),
      weight: weight === undefined ? undefined : arrowInfo(column(weight), weight),
    });
  }

  constructor(data: MatrixInput, options: DMatrixOptions = {}) {
    checkOptions('DMatrix', options, DMATRIX_OPTIONS);
    const parsed = parseMatrix(data, {
      missing: options.missing ?? NaN,
      names: options.featureNames ?? null,
      types: options.featureTypes ?? null,
      lenient: isLenient(options.unknownCategories ?? undefined),
    });
    this.#names = parsed.names;
    this.#types = parsed.types;
    this.#dataset = new Dataset(parsed.matrix);
    this.#dataset.categories = parsed.categories;
    this.#change(options);
  }

  #copy(v: Float32Array | null | undefined): Float32Array | null {
    if (v === null || v === undefined) return null;
    let copy = this.#copies.get(v);
    if (copy === undefined) this.#copies.set(v, (copy = v.slice()));
    return copy;
  }

  get #data(): FeatureMatrix | QuantizedMatrix {
    return this.#dataset.data as FeatureMatrix | QuantizedMatrix;
  }

  #fill(content: Readonly<Content>, info: Info): void {
    this.#names = content.names;
    this.#types = content.types;
    this.#dataset = new Dataset(content.matrix);
    this.#assign(info, content.categories);
  }

  /** Number of rows. */
  get numRows(): number {
    return this.#dataset.nRow;
  }

  /** Number of columns. */
  get numCols(): number {
    return this.#dataset.nCol;
  }

  /** Number of values that are not missing. */
  get numPresent(): number {
    return this.#dataset.data.nnz;
  }

  /** Names of the columns or `null`. */
  get featureNames(): readonly string[] | null {
    return this.#names;
  }

  /** Types of the columns or `null`. */
  get featureTypes(): readonly FeatureType[] | null {
    return this.#types;
  }

  /**
   * Labels in row-major order or `null`. Like all arrays read from a `DMatrix` this is a copy, which loss
   * functions and metrics of your own get anew in every round. {@link DMatrix.set} changes the labels that
   * training sees.
   */
  get label(): Float32Array | null {
    return this.#copy(this.#info.labels?.values);
  }

  /** Number of targets per row. */
  get numTargets(): number {
    return this.#info.labels?.cols ?? 1;
  }

  /** Weights of the rows, or of the query groups, or `null`. */
  get weight(): Float32Array | null {
    return this.#copy(this.#info.weights);
  }

  /** Margins to start from in row-major order or `null`. */
  get baseMargin(): Float32Array | null {
    return this.#copy(this.#info.baseMargin?.values);
  }

  /** Number of rows in every query group or `null`. */
  get group(): Uint32Array | null {
    const ptr = this.#info.groupPtr;
    return ptr === null ? null : ptr.subarray(1).map((v, i) => v - ptr[i]!);
  }

  /** Lower ends of the label intervals or `null`. */
  get labelLowerBound(): Float32Array | null {
    return this.#copy(this.#info.labelLowerBound);
  }

  /** Upper ends of the label intervals or `null`. */
  get labelUpperBound(): Float32Array | null {
    return this.#copy(this.#info.labelUpperBound);
  }

  /** Weights of the columns in column sampling or `null`. */
  get featureWeights(): Float32Array | null {
    return this.#copy(this.#info.featureWeights);
  }

  /**
   * Replaces information about the rows. Entries that are left out keep their value, `null` removes
   * them.
   *
   * @example
   * ```ts
   * dtrain.set({ weight: rows.map((r) => r.exposure) });
   * ```
   */
  set(info: MetaInfo): this {
    checkOptions('set', info, INFO_OPTIONS);
    this.#change(info);
    return this;
  }

  #change(info: MetaInfo): void {
    this.#assign(readInfo(info, this.#info, this), this.#dataset.categories);
  }

  /** Renames the columns. `null` removes the names. */
  setFeatureNames(names: readonly string[] | null): this {
    if (names !== null) {
      checkFeatureNames(names);
      if (names.length !== this.numCols) throw invalidData(`Expected ${this.numCols} feature names, received ${names.length}.`);
    }
    this.#names = names === null ? null : names.slice();
    return this;
  }

  /**
   * New matrix with the given rows in the given order. When the data has query groups, the rows cover
   * whole groups, which keep their weights.
   */
  slice(rows: ArrayLike<number>): DMatrix {
    return sliceInto(this, rows, new DMatrix(NO_DATA));
  }

  /** @internal Shown by `console.log` in Node. */
  [Symbol.for('nodejs.util.inspect.custom')](): object {
    const { numRows, numCols, featureNames } = this;
    return Object.assign(Object.create({ constructor: this.constructor }) as object, { numRows, numCols, featureNames });
  }

  /** Names behind the codes of the categorical columns, `null` for all other columns. */
  get categories(): readonly (readonly (string | number)[] | null)[] | null {
    return this.#dataset.categories.list();
  }

  /** Attaches metadata to a fresh data set, so that models notice the change. */
  #assign(info: Info, categories: Categories): void {
    const d = new Dataset(this.#dataset.data);
    d.labels = info.labels;
    d.weights = info.weights;
    d.baseMargin = info.baseMargin;
    d.groupPtr = info.groupPtr;
    d.labelLowerBound = info.labelLowerBound;
    d.labelUpperBound = info.labelUpperBound;
    d.featureWeights = info.featureWeights;
    d.isCat = markCategorical(this.#types);
    d.categories = categories;
    this.#dataset = d;
    this.#info = info;
  }
}
