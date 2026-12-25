import { DMatrix, type XGBoostErrorCode } from '../../src/index.ts';

/** Repeatable numbers between 0 and 1. */
export function numbers(seed: number): () => number {
  let s = seed;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Rows with three features, a real target and a class derived from it. */
export function problem(n = 200, seed = 1): { x: number[][]; y: number[]; label: number[] } {
  const next = numbers(seed);
  const x = Array.from({ length: n }, () => [next() * 4 - 2, next() * 4 - 2, next()]);
  const y = x.map(([a, b, c]) => a! * 2 - b! * b! + c!);
  return { x, y, label: y.map((v) => (v > 0 ? 1 : 0)) };
}

export function matrix(kind: 'y' | 'label' = 'y', n = 200, seed = 1): DMatrix {
  const p = problem(n, seed);
  return new DMatrix(p.x, { label: p[kind] });
}

/** Expectation for `assert.throws`: the code and a part of the message. */
export function failure(code: XGBoostErrorCode, message: RegExp): { name: string; code: string; message: RegExp } {
  return { name: 'XGBoostError', code, message };
}
