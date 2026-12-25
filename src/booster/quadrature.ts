/**
 * The inner loop of SHAP values: a tree as a flat list of steps, carried out for one row at a time by a
 * WebAssembly kernel or by plain loops with the same results.
 *
 * Every step belongs to an edge and works on the values at the 8 nodes of a Gauss-Legendre rule. The way
 * down multiplies the factors of the edges, the way up adds the subtrees and takes the integral.
 */
import { branchIf, compile, ELSE, END, F32, f32 as F, get, I32, i32, IF, LOOP, reuse, set, tee, V128, v128 } from '../math/wasm.ts';

const f32 = Math.fround;
export const POINTS = 8;

function legendre(n: number, x: number): number {
  let p0 = 1;
  if (n === 0) return p0;
  let p1 = x;
  for (let k = 2; k <= n; ++k) {
    const pk = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
    p0 = p1;
    p1 = pk;
  }
  return p1;
}

function legendreDerivative(n: number, x: number, pn: number): number {
  return (n * (x * pn - legendre(n - 1, x))) / (x * x - 1);
}

const { nodes: NODES, weights: WEIGHTS } = ((): { nodes: Float32Array; weights: Float32Array } => {
  const nodes = new Float32Array(POINTS);
  const weights = new Float32Array(POINTS);
  for (let i = 0; i < POINTS; ++i) {
    let x = Math.cos((Math.PI * (i + 0.75)) / (POINTS + 0.5));
    for (let iter = 0; iter < 64; ++iter) {
      const pn = legendre(POINTS, x);
      const dx = pn / legendreDerivative(POINTS, x, pn);
      x -= dx;
      if (Math.abs(dx) < 1e-15) break;
    }
    const d = legendreDerivative(POINTS, x, legendre(POINTS, x));
    nodes[POINTS - 1 - i] = 0.5 * (x + 1);
    weights[POINTS - 1 - i] = 0.5 * (2 / ((1 - x * x) * d * d));
  }
  return { nodes, weights };
})();

// Factors of one edge at every node: on the way down, their divisor, on the way up, and those for
// interactions with the edges below.
const DIVISOR = POINTS;
const UP = 2 * POINTS;
const PAIR = 3 * POINTS;
/** Length of the factors of one edge. */
export const EDGE = 4 * POINTS;

export function writeFactors(out: Float32Array, at: number, enter: number, exit: number): void {
  const a = f32(enter - 1);
  const b = f32(exit - 1);
  for (let i = 0; i < POINTS; ++i) {
    const x = NODES[i]!;
    const down = f32(1 + f32(a * x));
    const divisor = f32(1 + f32(b * x));
    out[at + i] = down;
    out[at + DIVISOR + i] = divisor;
    out[at + UP + i] = f32(a / down) - f32(b / divisor);
    out[at + PAIR + i] = a / down;
  }
}

/** Kinds of steps. A leaf combines the way down and the way up. */
export const DOWN = 0;
export const RETURN = 1;
export const LEAF = 2;
/** Added to the way up of a right child, which joins the sum of its sibling. */
export const SECOND = 4;

/** Numbers per step: kind, level, edge, sum of the feature, first and last pair. All but the kind count bytes. */
export const STEP = 6;

/** Steps for all edges of a tree. */
export interface Steps {
  readonly steps: Int32Array;
  /** For interactions: an edge above and the sum that belongs to the pair. */
  readonly pairs: Int32Array;
  /** Number of sums the steps add to. */
  readonly sums: number;
}

/** Everything the steps need that does not depend on the row. */
export interface Tables {
  readonly factors: Float32Array;
  /** Leaf values times the share of the cover that reaches them, by edge. */
  readonly leaf: Float32Array;
  readonly depth: number;
}

/** Carries out the steps of the tree loaded last. */
export interface Runner {
  /** Position of the factors by edge in bytes, plus 1 when the way down is divided by them. */
  readonly chosen: Int32Array;
  readonly sums: Float32Array;
  run(weight: number): void;
}

/** Loop over the steps in WebAssembly. */
const instantiate = reuse(compile<{ run: (...args: number[]) => void }>(() => {
  const [steps, end, chosen, leaf, down, up, factors, sums, pairs, weight] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] as const;
  const [kind, level, edge, k, sum, total, a, b, s, t] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19] as const;
  const [pair, last] = [20, 21] as const;
  const field = (i: number): number[][] => [get(steps), i32.load(4 * i)];
  const values = (base: number, offset: number): number[][] => [get(base), get(level), i32.add, v128.load(offset)];
  const factor = (i: number): number[][] => [get(k), v128.load(4 * i)];
  const store = (base: number, offset: number, v: number): number[][] => [get(base), get(level), i32.add, get(v), v128.store(offset)];
  const half = (v: number, code: number[][]): number[][] => [...code, set(v)];
  /** Adds the lanes of `s` and `t` one after another. */
  const integrate = [F.constant(0), ...[s, t].flatMap((v) => [0, 1, 2, 3].flatMap((i) => [get(v), v128.lane(i), F.add]))];
  /** Adds the weighted number `total` to the sum at an address. */
  const accumulate = [tee(sum), get(sum), F.load(), get(weight), get(total), F.mul, F.add, F.store()];
  const weights = [WEIGHTS.subarray(0, 4), WEIGHTS.subarray(4, 8)] as const;
  const code: number[][] = [
    LOOP,
    ...[...field(0), set(kind), ...field(1), set(level), ...field(2), tee(edge)],
    ...[get(chosen), i32.add, i32.load(), tee(pair), i32.constant(-2), i32.and, get(factors), i32.add, set(k)],
    ...[get(kind), i32.constant(RETURN), i32.and, IF],
    ...half(a, values(up, 32)),
    ...half(b, values(up, 48)),
    ELSE,
    ...half(a, [...values(down, 0), ...factor(0), v128.mulF32]),
    ...half(b, [...values(down, 16), ...factor(4), v128.mulF32]),
    ...[get(pair), i32.constant(1), i32.and, IF],
    ...half(a, [get(a), ...factor(DIVISOR), v128.divF32]),
    ...half(b, [get(b), ...factor(DIVISOR + 4), v128.divF32]),
    END,
    ...[get(kind), i32.constant(LEAF), i32.and, IF],
    ...[get(leaf), get(edge), i32.add, v128.loadSplat(), tee(s), get(a), v128.mulF32, set(a)],
    ...[get(s), get(b), v128.mulF32, set(b)],
    ELSE,
    ...store(down, 32, a),
    ...store(down, 48, b),
    END,
    END,
    ...[get(kind), i32.constant(RETURN | LEAF), i32.and, IF],
    ...half(s, [v128.constant(weights[0]), get(a), ...factor(UP), v128.mulF32, v128.mulF32]),
    ...half(t, [v128.constant(weights[1]), get(b), ...factor(UP + 4), v128.mulF32, v128.mulF32]),
    ...[...integrate, set(total)],
    ...[get(kind), i32.constant(SECOND), i32.and, IF],
    ...half(a, [...values(up, 0), get(a), v128.addF32]),
    ...half(b, [...values(up, 16), get(b), v128.addF32]),
    END,
    ...store(up, 0, a),
    ...store(up, 16, b),
    ...[get(sums), ...field(3), i32.add, ...accumulate],
    ...[get(pairs), ...field(4), i32.add, set(pair), get(pairs), ...field(5), i32.add, set(last)],
    ...[get(pair), get(last), i32.less, IF],
    // The products of the pair loop take the place of `a` and `b`, which are stored already.
    ...half(a, [get(s)]),
    ...half(b, [get(t)]),
    LOOP,
    ...[get(chosen), get(pair), i32.load(), i32.add, i32.load(), i32.constant(-2), i32.and, get(factors), i32.add, set(k)],
    ...half(s, [get(a), ...factor(PAIR), v128.mulF32]),
    ...half(t, [get(b), ...factor(PAIR + 4), v128.mulF32]),
    ...[...integrate, set(total)],
    ...[get(sums), get(pair), i32.load(4), i32.add, ...accumulate],
    ...[get(pair), i32.constant(8), i32.add, tee(pair), get(last), i32.less, branchIf(0)],
    END,
    END,
    END,
    ...[get(steps), i32.constant(4 * STEP), i32.add, tee(steps), get(end), i32.less, branchIf(0)],
    END,
  ];
  return [
    {
      name: 'run',
      params: [I32, I32, I32, I32, I32, I32, I32, I32, I32, F32],
      locals: [[5, I32], [1, F32], [4, V128], [2, I32]],
      code,
    },
  ];
}));

/** Prepares the kernel for a tree, or returns null when it is unavailable. */
function kernel(t: Tables, s: Steps): Runner | null {
  const nodes = t.leaf.length;
  const levels = 4 * POINTS * (t.depth + 1);
  let bytes = 0;
  const place = (size: number): number => {
    const at = bytes;
    bytes += (size + 15) & ~15;
    return at;
  };
  const [down, up, factors, steps, pairs] = [levels, levels, 4 * t.factors.length, 4 * s.steps.length, 4 * s.pairs.length].map(place) as [
    number, number, number, number, number,
  ];
  const [chosen, leaf, sums] = [4 * nodes, 4 * nodes, 4 * s.sums].map(place) as [number, number, number];
  const wasm = instantiate(bytes);
  if (wasm === null) return null;
  const { calls, buffer } = wasm;
  new Float32Array(buffer, down, POINTS).fill(1);
  new Float32Array(buffer, factors).set(t.factors);
  new Float32Array(buffer, leaf).set(t.leaf);
  new Int32Array(buffer, steps).set(s.steps);
  new Int32Array(buffer, pairs).set(s.pairs);
  const end = steps + 4 * s.steps.length;
  return {
    chosen: new Int32Array(buffer, chosen, nodes),
    sums: new Float32Array(buffer, sums, s.sums),
    run: (weight) => calls.run(steps, end, chosen, leaf, down, up, factors, sums, pairs, weight),
  };
}

function loops({ factors, leaf, depth }: Tables, { steps, pairs, sums: numSums }: Steps): Runner {
  const down = new Float32Array((depth + 1) * POINTS).fill(1, 0, POINTS);
  const up = new Float32Array((depth + 1) * POINTS);
  const terms = new Float32Array(POINTS);
  const chosen = new Int32Array(leaf.length);
  const sums = new Float32Array(numSums);
  const run = (weight: number): void => {
    for (let at = 0; at < steps.length; at += STEP) {
      const kind = steps[at]!;
      const level = steps[at + 1]! >> 2;
      const edge = steps[at + 2]! >> 2;
      const choice = chosen[edge]!;
      const k = choice >> 2;
      const divided = (choice & 1) === 1;
      if (kind === DOWN) {
        for (let i = 0; i < POINTS; ++i) {
          const v = f32(down[level + i]! * factors[k + i]!);
          down[level + POINTS + i] = divided ? v / factors[k + DIVISOR + i]! : v;
        }
        continue;
      }
      const isLeaf = (kind & LEAF) !== 0;
      const second = (kind & SECOND) !== 0;
      const scale = leaf[edge]!;
      let total = 0;
      for (let i = 0; i < POINTS; ++i) {
        let v: number;
        if (isLeaf) {
          v = f32(down[level + i]! * factors[k + i]!);
          if (divided) v = f32(v / factors[k + DIVISOR + i]!);
          v = f32(v * scale);
        } else v = up[level + POINTS + i]!;
        const term = f32(WEIGHTS[i]! * f32(v * factors[k + UP + i]!));
        terms[i] = term;
        total = f32(total + term);
        up[level + i] = second ? up[level + i]! + v : v;
      }
      sums[steps[at + 3]! >> 2]! += f32(weight * total);
      for (let p = steps[at + 4]! >> 2; p < steps[at + 5]! >> 2; p += 2) {
        const other = (chosen[pairs[p]! >> 2]! >> 2) + PAIR;
        let pair = 0;
        for (let i = 0; i < POINTS; ++i) pair = f32(pair + f32(terms[i]! * factors[other + i]!));
        sums[pairs[p + 1]! >> 2]! += f32(weight * pair);
      }
    }
  };
  return { chosen, sums, run };
}

/** Loads a tree. The runner is valid until the next call. */
export function runner(tables: Tables, steps: Steps): Runner {
  return kernel(tables, steps) ?? loops(tables, steps);
}
