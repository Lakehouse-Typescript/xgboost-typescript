/** Training data with its metadata and the derived layouts the tree methods need. */
import { invalidParam, unsupported } from '../errors.ts';
import { BinnedMatrix } from './binned.ts';
import { extendCuts, findHighest, mergeWeights, rowWeights, sketchCuts, sketchCutsSorted, type Cuts } from './cuts.ts';
import { Kept } from '../threads/memory.ts';
import { threads } from '../threads/pool.ts';
import { Categories } from './categories.ts';
import { linearColumns, type LinearColumns } from './linear.ts';
import { shapeOf, sortColumns, toColumns, type BinnedRows, type ColumnMatrix, type FeatureMatrix, type Shape } from './matrix.ts';
import { QuantizedMatrix } from './quantized.ts';
import { sharedColumns, sharedRows, sortTogether } from './team.ts';

/** Work of a loop over rows, in cells. */
export const ROW_CELLS = 8;

/** Row-major matrix of single precision values. */
export interface Targets {
  readonly values: Float32Array;
  readonly cols: number;
}

/** Bins and the boundaries to make them again. */
interface Bins {
  readonly cuts: Cuts;
  readonly made: Kept<BinnedMatrix>;
}

export class Dataset {
  readonly data: FeatureMatrix | BinnedRows;
  labels: Targets | null = null;
  /** Per row, or per query group when groups are set. */
  weights: Float32Array | null = null;
  baseMargin: Targets | null = null;
  groupPtr: Uint32Array | null = null;
  labelLowerBound: Float32Array | null = null;
  labelUpperBound: Float32Array | null = null;
  featureWeights: Float32Array | null = null;
  isCat: Uint8Array | null = null;
  /** Names behind the codes of categorical columns, when the input had any. */
  categories: Categories = Categories.none;

  /** Bins of the `hist` tree method by their number. */
  private readonly bins = new Map<number, Bins>();
  /** Sketching and binning need the same counts of present values per column. */
  private shape: Shape | null = null;
  /** Bins of the `approx` tree method. They depend on the gradient of the model that made them. */
  private approx: (Bins & { readonly maxBin: number }) | null = null;
  private byColumn: ColumnMatrix | null = null;
  private sorted: ColumnMatrix | null = null;
  private density: Float32Array | null = null;
  /** Columns of the linear models trained on this data. */
  linear: LinearColumns | null = null;
  private readonly sharedData = new Kept<FeatureMatrix | BinnedRows>();
  private readonly sharedBins = new Kept<BinnedMatrix>();
  private readonly sharedColumns = new Kept<ColumnMatrix>();

  constructor(data: FeatureMatrix | BinnedRows) {
    this.data = data;
  }

  get nRow(): number {
    return this.data.nRow;
  }
  get nCol(): number {
    return this.data.nCol;
  }

  /** The values, where the data still has them. */
  get table(): FeatureMatrix {
    if (this.data.kind !== 'bins') return this.data;
    throw unsupported('A `QuantileDMatrix` holds the bins of the `hist` tree method. Use a `DMatrix` for other tree methods and for `gblinear`.');
  }

  /** The data where all threads see it, for at least as long as the work goes on. */
  forThreads(): FeatureMatrix | BinnedRows {
    return this.sharedData.get(() => sharedRows(this.data));
  }

  /** The values for making bins, where the threads that do so see them. */
  private forBins(): FeatureMatrix {
    const { table } = this;
    return threads(table.values.length) > 1 ? (this.forThreads() as FeatureMatrix) : table;
  }

  private binShape(data: FeatureMatrix): Shape {
    return (this.shape ??= shapeOf(data));
  }

  /** Makes the bins, if need be in the memory of others that are out of use. */
  private make({ cuts, made }: Bins, spare: BinnedMatrix | null = null): BinnedMatrix {
    return made.get(() => {
      const data = this.forBins();
      return new BinnedMatrix(this.binShape(data), cuts, this.isCat, false, spare).push(data);
    }, (bins) => bins.suits());
  }

  private sketch(maxBin: number, hessian: Float32Array | null = null): Cuts {
    const { isCat, weights, groupPtr } = this;
    const data = this.forBins();
    return sketchCuts({ data, sizes: this.binShape(data).sizes, isCat, weights, groupPtr }, maxBin, hessian);
  }

  /** Most bins of a column, when the data came with bins. */
  get maxBin(): number | null {
    return this.data instanceof QuantizedMatrix ? this.data.maxBin : null;
  }

  /** Boundaries of the bins of the `hist` tree method. */
  cuts(maxBin: number): Cuts {
    return this.quantized(maxBin)?.bins.cuts ?? this.binsFor(maxBin).cuts;
  }

  /** Quantized data for the `hist` tree method. */
  histBins(maxBin: number): BinnedMatrix {
    const bins = this.quantized(maxBin)?.bins;
    if (bins === undefined) return this.make(this.binsFor(maxBin));
    return bins.suits() ? bins : this.sharedBins.get(() => bins.together(), (own) => own.suits());
  }

  /** The bins that came with the data, if any. */
  private quantized(maxBin: number): QuantizedMatrix | null {
    if (!(this.data instanceof QuantizedMatrix)) return null;
    if (this.data.maxBin !== maxBin) {
      const { maxBin: own } = this.data;
      throw invalidParam(`The \`QuantileDMatrix\` was made with \`maxBin: ${own}\`, now \`maxBin\` is ${maxBin}. Set the same number for all data and in the parameters.`);
    }
    return this.data;
  }

  /** Bins in place of the values, with the given boundaries or else with those that suit the values. */
  quantize(maxBin: number, given: Cuts | null): QuantizedMatrix {
    const { table, isCat } = this;
    let cuts: Cuts;
    if (given === null) cuts = this.sketch(maxBin);
    else {
      const highest = new Float64Array(this.nCol).fill(-Infinity);
      findHighest(table, isCat, highest);
      cuts = extendCuts(given, isCat, highest);
    }
    this.sharedData.drop();
    return new QuantizedMatrix(new BinnedMatrix(this.binShape(table), cuts, isCat, true).push(table), maxBin);
  }

  private binsFor(maxBin: number): Bins {
    // XGBoost keeps one set of bins, so `approx` starts anew after `hist`.
    this.approx?.made.drop();
    this.approx = null;
    let bins = this.bins.get(maxBin);
    if (bins === undefined) {
      bins = { cuts: this.sketch(maxBin), made: new Kept() };
      // Two entries serve two models that take turns on the same data.
      for (const [key, { made }] of this.bins) {
        if (this.bins.size < 2) break;
        made.drop();
        this.bins.delete(key);
      }
      this.bins.set(maxBin, bins);
    }
    return bins;
  }

  /** Quantized data for the `approx` tree method, weighted by the hessian. */
  approxBins(maxBin: number, hessian: Float32Array, regenerate: boolean): BinnedMatrix {
    let spare: BinnedMatrix | null = null;
    if (regenerate || this.approx?.maxBin !== maxBin) {
      spare = this.approx?.made.drop() ?? null;
      const cuts = regenerate
        ? sketchCutsSorted(threads(this.data.nnz) > 1 ? this.columnsForThreads() : this.sortedColumns(), this.isCat, mergeWeights(hessian, rowWeights(this, this.nRow)), maxBin)
        : this.sketch(maxBin, hessian);
      this.approx = { maxBin, cuts, made: new Kept() };
    }
    return this.make(this.approx, spare);
  }

  /** Present values column by column in row order. */
  columns(): ColumnMatrix {
    return (this.byColumn ??= toColumns(this.table));
  }

  /** Columns for a linear model, which may want their sums in blocks. */
  forLinear(blocks: boolean): LinearColumns {
    if (this.linear === null || (blocks && !this.linear.blocks)) this.linear = linearColumns(this.table, blocks);
    return this.linear;
  }

  /** Columns sorted by value. */
  sortedColumns(): ColumnMatrix {
    if (this.sorted !== null) return this.sorted;
    const columns = this.columns();
    const size = threads(columns.row.length);
    return (this.sorted = size > 1 ? sortTogether(size, columns) : sortColumns(columns));
  }

  /** The same where all threads see them, for at least as long as the work goes on. */
  columnsForThreads(): ColumnMatrix {
    return this.sharedColumns.get(() => sharedColumns(this.sortedColumns()));
  }

  /** Fraction of present values per column in single precision. */
  columnDensity(): Float32Array {
    if (this.density !== null) return this.density;
    const { colPtr } = this.sortedColumns();
    const n = Math.fround(this.nRow);
    this.density = new Float32Array(this.nCol);
    for (let f = 0; f < this.nCol; ++f) {
      const missing = this.nRow - (colPtr[f + 1]! - colPtr[f]!);
      this.density[f] = 1 - Math.fround(Math.fround(missing) / n);
    }
    return this.density;
  }
}
