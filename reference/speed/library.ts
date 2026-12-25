/**
 * Times this package on the data of `reference.py`.
 *
 * Usage: node reference/speed/library.ts FOLDER [THREADS]
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DMatrix, train, type Params } from '../../src/index.ts';

const SETS = { wide: [100, 50], medium: [30, 50], large: [28, 20] } as const;
const folder = process.argv[2]!;
const nthread = Number(process.argv[3] ?? 1);

function load(name: string): Float32Array {
  const bytes = readFileSync(join(folder, name));
  return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
}

function best<T>(run: () => T, times: number): [number, T] {
  let fastest = Infinity;
  let result!: T;
  for (let i = 0; i < times; ++i) {
    const start = performance.now();
    result = run();
    fastest = Math.min(fastest, performance.now() - start);
  }
  return [fastest, result];
}

for (const [name, [cols, rounds]] of Object.entries(SETS)) {
  const data = load(`${name}.x`);
  const label = load(`${name}.y`);
  const shape = [label.length, cols] as const;
  const params: Params = { objective: 'binary:logistic', nthread };
  const [fit, booster] = best(() => train(params, new DMatrix({ data, shape }, { label }), { numBoostRound: rounds }).booster, 5);
  const [predict] = best(() => booster.predict({ data, shape }), 5);
  const few = { data: data.subarray(0, 2000 * cols), shape: [2000, cols] as const };
  const [shap] = best(() => booster.predictContributions(few), 5);
  const rows = Array.from({ length: 500 }, (_, i) => [data.subarray(i * cols, (i + 1) * cols)]);
  const single = best(() => rows.map((row) => booster.predict(row)), 20)[0] / 500;
  console.log(`${name}: train ${fit.toFixed(0)} ms, predict ${predict.toFixed(0)} ms, shap ${shap.toFixed(0)} ms, one row ${single.toFixed(4)} ms`);
}
