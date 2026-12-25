/** Bins of very sparse data, row by row. */
export interface SparseBins {
  /** Row offsets. */
  readonly rowPtr: Uint32Array | Float64Array;
  /** Bins of all rows, counted across the features. */
  readonly rowBins: Uint32Array;
  /** First bin of every feature. */
  readonly ptrs: Uint32Array;
  readonly featureOfBin: Uint32Array;
}

/** Adds the gradients of `rows[beg, end)`, or of these rows themselves when null, to a histogram. */
export function addRows(
  { rowPtr, rowBins }: SparseBins,
  data: Float32Array,
  base: number,
  rows: Uint32Array | null,
  beg: number,
  end: number,
  h: Float64Array,
): void {
  for (let i = beg; i < end; ++i) {
    const r = rows === null ? i : rows[i]!;
    const g = data[base + 2 * r]!;
    const q = data[base + 2 * r + 1]!;
    for (let j = rowPtr[r]!, e = rowPtr[r + 1]!; j < e; ++j) {
      const a = 2 * rowBins[j]!;
      h[a]! += g;
      h[a + 1]! += q;
    }
  }
}

/** Groups of neighbouring features with about as many values each, which threads can add up at the same time. */
export interface SparseParts {
  /** First feature of every part, and the number of features. */
  readonly features: Uint32Array;
  /** By row and part, how many entries of the row come before. */
  readonly before: Uint32Array;
}

/** Finds the parts of all rows. */
export function splitRows({ rowPtr, rowBins, ptrs }: SparseBins, { features, before }: SparseParts): void {
  const parts = features.length - 1;
  const limits = features.map((f) => ptrs[f]!);
  for (let r = 0; r + 1 < rowPtr.length; ++r) {
    const from = rowPtr[r]!;
    const to = rowPtr[r + 1]!;
    for (let p = 0, j = from; p < parts; ++p) {
      while (j < to && rowBins[j]! < limits[p]!) ++j;
      before[r * parts + p] = j - from;
    }
  }
}

/** Like {@link addRows} for the parts from `first` to `last` alone. */
export function addParts(
  bins: SparseBins,
  { features, before }: SparseParts,
  first: number,
  last: number,
  data: Float32Array,
  base: number,
  rows: Uint32Array,
  beg: number,
  end: number,
  h: Float64Array,
): void {
  const parts = features.length - 1;
  if (first === 0 && last === parts) return addRows(bins, data, base, rows, beg, end, h);
  const { rowPtr, rowBins } = bins;
  for (let i = beg; i < end; ++i) {
    const r = rows[i]!;
    const from = rowPtr[r]!;
    const j0 = from + before[r * parts + first]!;
    const j1 = last === parts ? rowPtr[r + 1]! : from + before[r * parts + last]!;
    if (j0 === j1) continue;
    const g = data[base + 2 * r]!;
    const q = data[base + 2 * r + 1]!;
    for (let j = j0; j < j1; ++j) {
      const a = 2 * rowBins[j]!;
      h[a]! += g;
      h[a + 1]! += q;
    }
  }
}

/** Marks the features of some parts with values in `rows[beg, end)`, or all of them when there are enough values to reach most. */
export function markParts(
  { rowPtr, rowBins, featureOfBin }: SparseBins,
  { features, before }: SparseParts,
  first: number,
  last: number,
  rows: Uint32Array,
  beg: number,
  end: number,
  out: Uint8Array,
): void {
  const parts = features.length - 1;
  const from = (r: number): number => rowPtr[r]! + before[r * parts + first]!;
  const to = (r: number): number => (last === parts ? rowPtr[r + 1]! : rowPtr[r]! + before[r * parts + last]!);
  const f0 = features[first]!;
  const f1 = features[last]!;
  let entries = 0;
  for (let i = beg; i < end && entries <= 4 * (f1 - f0); ++i) entries += to(rows[i]!) - from(rows[i]!);
  const most = entries > 4 * (f1 - f0);
  out.fill(most ? 1 : 0, f0, f1);
  if (most) return;
  for (let i = beg; i < end; ++i) for (let j = from(rows[i]!), e = to(rows[i]!); j < e; ++j) out[featureOfBin[rowBins[j]!]!] = 1;
}

/** Marks the features of `rows[beg, end)` in `out`, or returns false when the rows have enough values to reach most of them. */
export function markFeatures({ rowPtr, rowBins, featureOfBin }: SparseBins, rows: Uint32Array, beg: number, end: number, out: Uint8Array): boolean {
  let entries = 0;
  for (let i = beg; i < end; ++i) entries += rowPtr[rows[i]! + 1]! - rowPtr[rows[i]!]!;
  if (entries > 4 * out.length) return false;
  out.fill(0);
  for (let i = beg; i < end; ++i) {
    const r = rows[i]!;
    for (let j = rowPtr[r]!, e = rowPtr[r + 1]!; j < e; ++j) out[featureOfBin[rowBins[j]!]!] = 1;
  }
  return true;
}

/** Empties the slots of the marked features from `first` to `last`, or of all when there are no marks. */
export function clearFeatures(h: Float64Array, used: Uint8Array | null, histPtr: Uint32Array, first = 0, last = histPtr.length - 1): void {
  if (used === null) h.fill(0);
  else for (let f = first; f < last; ++f) if (used[f] === 1) h.fill(0, 2 * histPtr[f]!, 2 * histPtr[f + 1]!);
}

/** Takes the slots from `from` to `to` of one histogram off those of another. */
export function subtract(h: Float64Array, other: Float64Array, from: number, to: number): void {
  for (let i = from; i < to; ++i) h[i]! -= other[i]!;
}

/** Bin of a row relative to the feature, or the number of its bins when the value is missing. */
export function binOf({ rowPtr, rowBins, ptrs }: SparseBins, row: number, f: number): number {
  const lo = ptrs[f]!;
  const hi = ptrs[f + 1]!;
  let a = rowPtr[row]!;
  let b = rowPtr[row + 1]!;
  while (a < b) {
    const mid = Math.floor((a + b) / 2);
    if (rowBins[mid]! < lo) a = mid + 1;
    else b = mid;
  }
  return a < rowPtr[row + 1]! && rowBins[a]! < hi ? rowBins[a]! - lo : hi - lo;
}
