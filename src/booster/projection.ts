/** Random projection of vector gradients onto fewer targets for growing vector-leaf trees. */
import { Mt19937, NormalDistribution } from '../math/random.ts';
import type { Gradient } from '../tree/sampler.ts';

/** Projects the `k` targets of a gradient onto `components` random orthonormal directions. */
export function projectGradient(g: Gradient, components: number, rng: Mt19937): Gradient {
  const { n, k } = g;
  const basis = orthonormalBasis(k, components, new Mt19937(rng.next()));
  const out = new Float32Array(2 * n * components);
  for (let j = 0; j < components; ++j) {
    const q = basis[j]!;
    for (let i = 0; i < n; ++i) {
      let grad = 0;
      let hess = 0;
      for (let t = 0; t < k; ++t) {
        const at = 2 * (t * n + i);
        grad += q[t]! * g.data[at]!;
        hess += q[t]! * q[t]! * g.data[at + 1]!;
      }
      const to = 2 * (j * n + i);
      out[to] = grad;
      out[to + 1] = hess;
    }
  }
  return { n, k: components, data: out };
}

function orthonormalBasis(targets: number, components: number, rng: Mt19937): Float64Array[] {
  const normal = new NormalDistribution();
  const basis: Float64Array[] = [];
  for (let j = 0; j < components; ++j) {
    const q = new Float64Array(targets);
    for (let t = 0; t < targets; ++t) q[t] = normal.next(rng);
    for (let pass = 0; pass < 2; ++pass) {
      for (const prev of basis) {
        let dot = 0;
        for (let t = 0; t < targets; ++t) dot += prev[t]! * q[t]!;
        for (let t = 0; t < targets; ++t) q[t]! -= dot * prev[t]!;
      }
    }
    let norm = 0;
    for (let t = 0; t < targets; ++t) norm += q[t]! * q[t]!;
    norm = Math.sqrt(norm);
    for (let t = 0; t < targets; ++t) q[t]! /= norm;
    basis.push(q);
  }
  return basis;
}
