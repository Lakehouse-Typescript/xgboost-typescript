/**
 * Compresses recorded cases for `test/fixtures`.
 *
 * Usage: node reference/pack.ts cases.jsonl test/fixtures/name.jsonl.br
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { brotliCompressSync, constants } from 'node:zlib';

const [input, output] = process.argv.slice(2) as [string, string];
const cases = readFileSync(input, 'utf8').split('\n').filter((line) => line.startsWith('{"id"') && !line.includes('"skip"'));
const { BROTLI_PARAM_QUALITY, BROTLI_PARAM_LGWIN } = constants;
const packed = brotliCompressSync(`${cases.join('\n')}\n`, { params: { [BROTLI_PARAM_QUALITY]: 11, [BROTLI_PARAM_LGWIN]: 24 } });
writeFileSync(output, packed);
console.log(`${cases.length} cases, ${packed.length} bytes`);
