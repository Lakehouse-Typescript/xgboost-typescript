/**
 * Times this package on the tasks of `tasks.json` with the data of `tasks.py`.
 *
 * Usage: node reference/speed/tasks.ts FOLDER [THREADS]
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DMatrix, fromPythonParams, train, type FeatureType, type MatrixInput } from '../../src/index.ts';

interface Task {
  name: string;
  params: Record<string, unknown>;
  rounds: number;
  data?: 'categories' | 'sparse';
  label?: string;
  group?: number;
}

const folder = process.argv[2]!;
const nthread = Number(process.argv[3] ?? 1);
const read = (name: string): ArrayBuffer => Uint8Array.from(readFileSync(join(folder, name))).buffer;
const floats = (name: string): Float32Array => new Float32Array(read(`${name}.f32`));

const ROWS = 50_000;
const COLS = 20;
const inputs: Record<string, MatrixInput> = {
  numbers: { data: floats('numbers'), shape: [ROWS, COLS] },
  categories: { data: floats('categories'), shape: [ROWS, COLS] },
  sparse: {
    format: 'csr',
    data: floats('values'),
    indices: new Int32Array(read('indices.i32')),
    indptr: new Int32Array(read('indptr.i32')),
    shape: [10_000, 30_000],
  },
};
const featureTypes = Array.from({ length: COLS }, (_, f): FeatureType => (f < 5 ? 'c' : 'q'));

for (const task of JSON.parse(readFileSync(new URL('tasks.json', import.meta.url), 'utf8')) as Task[]) {
  const { data = 'numbers', rounds: numBoostRound } = task;
  const values = floats(data === 'sparse' ? 'sparse' : (task.label ?? 'signal'));
  const rows = data === 'sparse' ? 10_000 : ROWS;
  const options = {
    label: { data: values, shape: [rows, values.length / rows] as const },
    featureTypes: data === 'categories' ? featureTypes : undefined,
    group: task.group === undefined ? undefined : new Uint32Array(rows / task.group).fill(task.group),
  };
  let fastest = Infinity;
  for (let i = 0; i < 4; ++i) {
    const start = performance.now();
    train({ ...fromPythonParams({ verbosity: 0, ...task.params }), nthread }, new DMatrix(inputs[data]!, options), { numBoostRound });
    fastest = Math.min(fastest, performance.now() - start);
  }
  console.log(`${task.name}: ${fastest.toFixed(0)} ms`);
}
