import { readFileSync } from 'node:fs';
import { brotliDecompressSync } from 'node:zlib';
import { TreeTeam } from '../../src/tree/team.ts';
import { parseCase } from './text.ts';

/** Cases recorded with XGBoost 3.5.0 and compressed by `reference/pack.ts`. */
export function recorded(name: string, threads = 1): any[] {
  const packed = readFileSync(new URL(`../fixtures/${name}.jsonl.br`, import.meta.url));
  return brotliDecompressSync(packed).toString('utf8').trim().split('\n').map((line) => parseCase(line, threads));
}

/** Counts how often several threads fill histograms while `work` runs, which shows that they are there. */
export async function countTogether(work: () => void | Promise<void>): Promise<number> {
  const { build } = TreeTeam.prototype;
  let n = 0;
  TreeTeam.prototype.build = function (nodes) {
    ++n;
    build.call(this, nodes);
  };
  try {
    await work();
  } finally {
    TreeTeam.prototype.build = build;
  }
  return n;
}
