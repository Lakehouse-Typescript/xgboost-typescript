/**
 * Sorting with the exact element order libstdc++ produces. `std::sort` leaves equal keys in an
 * algorithm dependent order, and that order decides in which sequence XGBoost sums weights.
 */

/** `std::sort(first, last)` over an index permutation, ascending by `key[index]`. */
export function introsortIndex(idx: Uint32Array, key: Float32Array, first = 0, last = idx.length): void {
  if (last - first < 2) return;
  let lg = 31 - Math.clz32(last - first);
  introsortLoop(idx, key, first, last, (lg *= 2));
  if (last - first > 16) {
    insertionSort(idx, key, first, first + 16);
    for (let i = first + 16; i < last; ++i) linearInsert(idx, key, i);
  } else {
    insertionSort(idx, key, first, last);
  }
}

/** `std::sort` of numbers. The steps of the algorithm decide where NaN and the two zeros end up. */
export function introsort(values: Float32Array): void {
  let plain = true;
  for (let i = 0; i < values.length; ++i) {
    const v = values[i]!;
    if (v !== v || (v === 0 && 1 / v < 0)) plain = false;
  }
  if (plain) return void values.sort();
  const from = values.slice();
  const order = Uint32Array.from(from, (_, i) => i);
  introsortIndex(order, from);
  for (let i = 0; i < order.length; ++i) values[i] = from[order[i]!]!;
}

function linearInsert(a: Uint32Array, key: Float32Array, last: number): void {
  const v = a[last]!;
  const kv = key[v]!;
  let next = last - 1;
  while (kv < key[a[next]!]!) {
    a[last] = a[next]!;
    last = next;
    --next;
  }
  a[last] = v;
}

function insertionSort(a: Uint32Array, key: Float32Array, first: number, last: number): void {
  for (let i = first + 1; i < last; ++i) {
    const v = a[i]!;
    if (key[v]! < key[a[first]!]!) {
      a.copyWithin(first + 1, first, i);
      a[first] = v;
    } else {
      linearInsert(a, key, i);
    }
  }
}

function introsortLoop(a: Uint32Array, key: Float32Array, first: number, last: number, depth: number): void {
  while (last - first > 16) {
    if (depth === 0) {
      heapSort(a, key, first, last);
      return;
    }
    --depth;
    const cut = partitionPivot(a, key, first, last);
    introsortLoop(a, key, cut, last, depth);
    last = cut;
  }
}

function swap(a: Uint32Array, i: number, j: number): void {
  const t = a[i]!;
  a[i] = a[j]!;
  a[j] = t;
}

function partitionPivot(a: Uint32Array, key: Float32Array, first: number, last: number): number {
  const mid = first + ((last - first) >> 1);
  const ka = key[a[first + 1]!]!;
  const kb = key[a[mid]!]!;
  const kc = key[a[last - 1]!]!;
  if (ka < kb) {
    if (kb < kc) swap(a, first, mid);
    else if (ka < kc) swap(a, first, last - 1);
    else swap(a, first, first + 1);
  } else if (ka < kc) swap(a, first, first + 1);
  else if (kb < kc) swap(a, first, last - 1);
  else swap(a, first, mid);
  const pivot = key[a[first]!]!;
  let lo = first + 1;
  let hi = last;
  for (;;) {
    while (key[a[lo]!]! < pivot) ++lo;
    --hi;
    while (pivot < key[a[hi]!]!) --hi;
    if (!(lo < hi)) return lo;
    swap(a, lo, hi);
    ++lo;
  }
}

function adjustHeap(a: Uint32Array, key: Float32Array, first: number, hole: number, len: number, value: number): void {
  const top = hole;
  let child = hole;
  while (child < ((len - 1) >> 1)) {
    child = 2 * (child + 1);
    if (key[a[first + child]!]! < key[a[first + child - 1]!]!) --child;
    a[first + hole] = a[first + child]!;
    hole = child;
  }
  if ((len & 1) === 0 && child === ((len - 2) >> 1)) {
    child = 2 * (child + 1);
    a[first + hole] = a[first + child - 1]!;
    hole = child - 1;
  }
  let parent = (hole - 1) >> 1;
  const kv = key[value]!;
  while (hole > top && key[a[first + parent]!]! < kv) {
    a[first + hole] = a[first + parent]!;
    hole = parent;
    parent = (hole - 1) >> 1;
  }
  a[first + hole] = value;
}

function heapSort(a: Uint32Array, key: Float32Array, first: number, last: number): void {
  const len = last - first;
  if (len >= 2) {
    for (let parent = (len - 2) >> 1; parent >= 0; --parent) {
      adjustHeap(a, key, first, parent, len, a[first + parent]!);
    }
  }
  while (last - first > 1) {
    --last;
    const v = a[last]!;
    a[last] = a[first]!;
    adjustHeap(a, key, first, 0, last - first, v);
  }
}

const DIGITS = 2048;
/** Where the numbers with a digit go, for the lowest, the middle and the highest 11 bits. */
const places = [new Uint32Array(DIGITS), new Uint32Array(DIGITS), new Uint32Array(DIGITS)] as const;
/** Fewest numbers worth filling these lists. */
const LEAST = 1200;

/** Turns the numbers with each digit into the place of the first one. */
function toPlaces(): void {
  for (const count of places) {
    let sum = 0;
    for (let d = 0; d < DIGITS; ++d) {
      const n = count[d]!;
      count[d] = sum;
      sum += n;
    }
  }
}

/** Stable argsort of `key`, whose elements count as equal when they compare as equal. */
export function argsortStable(key: ArrayLike<number>, descending = false): Uint32Array {
  const n = key.length;
  const quick = key instanceof Float32Array && n >= LEAST ? argsortFloats(key, descending) : null;
  if (quick !== null) return quick;
  return mergeSort(key, descending);
}

/**
 * Order the values of a weighted sketch queue. Adding two weights is independent
 * of their order. Three or more can round differently, and tied zeros can change
 * the sign of a cut, so those queues need the reference permutation.
 */
export function orderWeighted(values: Float32Array, n: number): Uint32Array {
  // Avoid sorting twice on discrete columns. The full check below decides correctness.
  const sample = 128;
  const tryRadix = n >= LEAST && new Set(values.subarray(0, sample)).size === sample;
  const order = tryRadix ? argsortFloats(values.subarray(0, n), false) : null;
  if (order !== null && interchangeableTies(values, order)) {
    return order;
  }
  const idx = order ?? new Uint32Array(n);
  for (let i = 0; i < n; ++i) {
    idx[i] = i;
  }
  introsortIndex(idx, values);
  return idx;
}

function interchangeableTies(values: Float32Array, order: Uint32Array): boolean {
  let previous = values[order[0]!]!;
  let tied = false;
  for (let i = 1; i < order.length; ++i) {
    const v = values[order[i]!]!;
    if (v === previous && (tied || v === 0)) {
      return false;
    }
    tied = v === previous;
    previous = v;
  }
  return true;
}

/** The same by the bits of the numbers, 11 per pass. Returns null when one of them is NaN. */
function argsortFloats(key: Float32Array, descending: boolean): Uint32Array | null {
  const n = key.length;
  const bits = new Uint32Array(key.buffer, key.byteOffset, n);
  const from = new Uint32Array(n);
  const to = new Uint32Array(n);
  const order = new Uint32Array(n);
  const next = new Uint32Array(n);
  const [low, middle, high] = places;
  for (const count of places) count.fill(0);
  const flip = descending ? -1 : 0;
  for (let i = 0; i < n; ++i) {
    let k = bits[i]!;
    if ((k & 0x7fffffff) > 0x7f800000) return null;
    // Both zeros are the same number.
    if (k === 0x80000000) k = 0;
    // Flips the bits so that their order as integers is the one wanted.
    k ^= (k >> 31) | 0x80000000;
    k = (k ^ flip) >>> 0;
    from[i] = k;
    ++low[k & 2047]!;
    ++middle[(k >>> 11) & 2047]!;
    ++high[k >>> 22]!;
  }
  toPlaces();
  // The first pass starts in index order. The last only needs to emit indices.
  for (let i = 0; i < n; ++i) {
    const k = from[i]!;
    const at = low[k & 2047]!++;
    to[at] = k;
    order[at] = i;
  }
  for (let i = 0; i < n; ++i) {
    const k = to[i]!;
    const at = middle[(k >>> 11) & 2047]!++;
    from[at] = k;
    next[at] = order[i]!;
  }
  for (let i = 0; i < n; ++i) {
    order[high[from[i]! >>> 22]!++] = next[i]!;
  }
  return order;
}

/** Length of the pieces that a stable sort starts with. */
const CHUNK = 7;

/** Merges two neighbouring sorted parts of `from`, the first from `b` to `mid`, into the same place of `to`. */
function mergeParts(from: Uint32Array, b: number, mid: number, end: number, to: Uint32Array, key: Float64Array): void {
  let i = b;
  let j = mid;
  let at = b;
  while (i < mid && j < end) to[at++] = key[from[j]!]! < key[from[i]!]! ? from[j++]! : from[i++]!;
  while (i < mid) to[at++] = from[i++]!;
  while (j < end) to[at++] = from[j++]!;
}

/** Sorts `a` from `first` to `last` from the bottom up. */
function sortPart(a: Uint32Array, scratch: Uint32Array, first: number, last: number, key: Float64Array): void {
  for (let b = first; b < last; b += CHUNK) {
    const end = Math.min(b + CHUNK, last);
    for (let i = b + 1; i < end; ++i) {
      const v = a[i]!;
      const own = key[v]!;
      let j = i;
      if (own < key[a[b]!]!) while (j > b) a[j] = a[--j]!;
      else while (own < key[a[j - 1]!]!) a[j] = a[--j]!;
      a[j] = v;
    }
  }
  let from = a;
  let to = scratch;
  // An even number of passes brings everything back.
  for (let size = CHUNK, passes = 0; size < last - first || passes % 2 === 1; size *= 2, ++passes) {
    for (let b = first; b < last; b += 2 * size) mergeParts(from, b, Math.min(b + size, last), Math.min(b + 2 * size, last), to, key);
    [from, to] = [to, from];
  }
}

/** What short lists sort with, so that only their result is made anew. */
const shortKey = new Float64Array(LEAST);
const shortScratch = new Uint32Array(LEAST);

/**
 * Stable argsort in the steps of the C++ library that XGBoost uses. They matter when NaN is among the keys, which
 * is neither smaller nor larger than any number.
 */
function mergeSort(keys: ArrayLike<number>, descending: boolean): Uint32Array {
  const n = keys.length;
  const key = n > LEAST ? new Float64Array(n) : shortKey;
  const scratch = n > LEAST ? new Uint32Array(n) : shortScratch;
  const out = new Uint32Array(n);
  for (let i = 0; i < n; ++i) {
    key[i] = descending ? -keys[i]! : keys[i]!;
    out[i] = i;
  }
  const half = (n + 1) >> 1;
  sortPart(out, scratch, 0, half, key);
  sortPart(out, scratch, half, n, key);
  scratch.set(out);
  if (n % 2 === 0) {
    mergeParts(scratch, 0, half, n, out, key);
    return out;
  }
  // Halves of different size merge from the end.
  let i = half - 1;
  let j = n - 1;
  for (let at = n - 1; j >= half && i >= 0; --at) out[at] = key[scratch[j]!]! < key[scratch[i]!]! ? scratch[i--]! : scratch[j--]!;
  // What is left of the first half is in place already.
  while (j >= half) (out[j - half] = scratch[j]!), --j;
  return out;
}

/**
 * Sorts the first `n` numbers, none of them NaN, by their bits with 11 of them per pass. Returns the
 * array with the result, which is `a` or `scratch`.
 */
export function sortFloats(a: Float32Array, scratch: Float32Array, n: number): Float32Array {
  if (n < LEAST) {
    a.subarray(0, n).sort();
    return a;
  }
  const x = new Uint32Array(a.buffer, a.byteOffset, n);
  const y = new Uint32Array(scratch.buffer, scratch.byteOffset, n);
  const [low, middle, high] = places;
  for (const count of places) count.fill(0);
  for (let i = 0; i < n; ++i) {
    // Flips the bits so that their order as integers is that of the numbers.
    const bits = x[i]!;
    const k = bits ^ ((bits >> 31) | 0x80000000);
    x[i] = k;
    ++low[k & 2047]!;
    ++middle[(k >>> 11) & 2047]!;
    ++high[k >>> 22]!;
  }
  toPlaces();
  for (let i = 0; i < n; ++i) {
    const k = x[i]!;
    y[low[k & 2047]!++] = k;
  }
  for (let i = 0; i < n; ++i) {
    const k = y[i]!;
    x[middle[(k >>> 11) & 2047]!++] = k;
  }
  for (let i = 0; i < n; ++i) {
    const k = x[i]!;
    y[high[k >>> 22]!++] = k ^ ((~k >> 31) | 0x80000000);
  }
  return scratch;
}
