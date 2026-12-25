/** Gradients and predictions on several threads. */
import { ROW_CELLS } from '../data/dataset.ts';
import type { JsonObject } from '../io/json.ts';
import { allShared, sharedFloat32, toShared, type Numbers } from '../threads/memory.ts';
import { limits, parallel, reliably, threads, type Kind } from '../threads/pool.ts';
import { fillAlone, type Fill, type GradientInput, type Objective, type Outputs, type PartObjective } from './objective.ts';
import { createObjective } from './registry.ts';

/** An objective like that of the calling thread. */
function copy({ name, config }: { readonly name: string; readonly config: JsonObject }): Objective {
  const objective = createObjective(name);
  objective.loadConfig(config);
  return objective;
}

interface Raw {
  readonly name: string;
  readonly config: JsonObject;
  readonly input: GradientInput;
  readonly parts: number;
  /** Parts of a unit. */
  readonly size: number;
}

export const GRADIENTS: Kind<Raw, { raw: Raw; objective: PartObjective<GradientInput> }> = {
  id: 3,
  attach: (raw) => ({ raw, objective: copy(raw) as PartObjective<GradientInput> }),
  run({ raw: { input, parts, size }, objective }, _op, unit) {
    objective.fill(input, unit * size, Math.min((unit + 1) * size, parts));
  },
};

export const fillTogether: Fill = (objective, input, parts, cells) =>
  reliably(() => {
    const together = threads(parts * cells);
    if (together === 1) return fillAlone(objective, input, parts, cells);
    const shared = allShared(input);
    const size = Math.max(1, Math.round((limits.rows * ROW_CELLS) / cells));
    const raw: Raw = { name: objective.name, config: objective.saveConfig(), input: shared, parts, size };
    parallel(GRADIENTS, raw, 0, Math.ceil(parts / size), together);
    const results = Object.values(shared.out) as unknown[];
    Object.values(input.out).forEach((v: unknown, i) => {
      if (ArrayBuffer.isView(v) && v !== results[i]) (v as Numbers).set(results[i] as Numbers);
    });
  });

interface RawTransform {
  readonly name: string;
  readonly config: JsonObject;
  readonly margins: Outputs;
  readonly out: Float32Array;
  /** Rows of a unit. */
  readonly rows: number;
}

export const TRANSFORMS: Kind<RawTransform, { raw: RawTransform; objective: Objective }> = {
  id: 10,
  attach: (raw) => ({ raw, objective: copy(raw) }),
  run({ raw: { margins, out, rows }, objective }, _op, unit) {
    const { cols } = margins;
    const [begin, end] = [unit * rows * cols, (unit + 1) * rows * cols];
    const values = out.subarray(begin, end);
    values.set(margins.values.subarray(begin, end));
    objective.evalTransform({ values, cols });
  },
};

/** The values metrics are computed on, in memory that lasts as long as the running work. */
export const transformTogether = (objective: Objective, margins: Outputs): Float32Array =>
  reliably(() => {
    const { values, cols } = margins;
    const together = threads(values.length * ROW_CELLS);
    if (together === 1) {
      const out = values.slice();
      objective.evalTransform({ values: out, cols });
      return out;
    }
    const raw: RawTransform = {
      name: objective.name,
      config: objective.saveConfig(),
      margins: { values: toShared(values), cols },
      out: sharedFloat32(values.length),
      rows: limits.rows,
    };
    parallel(TRANSFORMS, raw, 0, Math.ceil(values.length / (cols * raw.rows)), together);
    return raw.out;
  });
