/**
 * Compares recorded cases with this library.
 *
 * Usage: node reference/compare.ts [--show N] [--case ID] [--threads N] cases.jsonl...
 *
 * With several threads even the smallest loops are shared, in every third case only those above a certain size.
 * On one thread every other case uses the kernels whatever its size.
 */
import { createReadStream } from 'node:fs';
import { createInterface } from 'node:readline';
import { parseArgs } from 'node:util';
import { compareApi } from '../test/support/api.ts';
import { compareBatches } from '../test/support/batches.ts';
import { compareCore, type Outcome } from '../test/support/core.ts';
import { countTogether } from '../test/support/fixtures.ts';
import { parseCase } from '../test/support/text.ts';
import { compareUpdates } from '../test/support/updates.ts';
import { limits } from '../src/threads/pool.ts';
import { setWarningHandler } from '../src/warnings.ts';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { show: { type: 'string', default: '5' }, case: { type: 'string' }, threads: { type: 'string', default: '1' } },
});
setWarningHandler(null);
const threads = Number(values.threads);
if (threads > 1) Object.assign(limits, { kernel: 1, threads: 0, loop: 1, rows: 16, prepare: 0, most: threads });
const { kernel } = limits;
let same = 0;
let different = 0;
let bothFailed = 0;
let skipped = 0;

async function compare(c: any): Promise<Outcome> {
  if (c.kind === 'batches') return compareBatches(c);
  if (['sequence', 'update', 'dropout'].includes(c.kind)) return compareUpdates(c);
  return c.kind ? { differences: compareApi(c), bothFailed: false } : compareCore(c);
}

const together = await countTogether(async () => {
  for (const file of positionals) {
    for await (const line of createInterface({ input: createReadStream(file, 'utf8') })) {
      if (!line.startsWith('{"id"')) continue;
      const c = parseCase(line, threads);
      if (values.case && c.id !== values.case) continue;
      if (c.skip) {
        ++skipped;
        continue;
      }
      const n = same + different + bothFailed;
      if (threads > 1) limits.threads = n % 3 === 2 ? 3000 : 0;
      else limits.kernel = n % 2 === 0 ? 1 : kernel;
      const r = await compare(c);
      if (r.bothFailed) ++bothFailed;
      else if (r.differences.length === 0) ++same;
      else if (++different <= Number(values.show)) {
        console.log(`\n${c.id} ${JSON.stringify(c.params)}`);
        for (const d of r.differences.slice(0, 6)) console.log(`  ${d.slice(0, 500)}`);
      }
    }
  }
});
console.log(JSON.stringify({ same, different, bothFailed, skipped, together }));
process.exitCode = different ? 1 : 0;
