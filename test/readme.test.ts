/** Compiles the examples of the README in strict mode and runs them. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const folder = mkdtempSync(join(root, 'test', '.readme-'));
after(() => rmSync(folder, { recursive: true, force: true }));

const examples = [...readFileSync(join(root, 'README.md'), 'utf8').matchAll(/```ts\n([\s\S]*?)```/g)].map((m) => m[1]!);
writeFileSync(join(folder, 'package.json'), '{ "type": "module" }');
examples.forEach((code, i) => writeFileSync(join(folder, `example${i}.ts`), code.replaceAll("'xgboost-typescript'", "'../../src/index.ts'")));

function run(command: string, args: string[]): void {
  try {
    execFileSync(command, args, { cwd: folder, stdio: 'pipe' });
  } catch (e) {
    const { stdout, stderr } = e as { stdout: Buffer; stderr: Buffer };
    assert.fail(`${stdout}${stderr}`);
  }
}

test('the examples compile', () => {
  const base = JSON.parse(readFileSync(join(root, 'tsconfig.json'), 'utf8')) as { compilerOptions: object };
  const compilerOptions = {
    ...base.compilerOptions,
    noEmit: true,
    noUnusedLocals: false,
    rewriteRelativeImportExtensions: false,
    rootDir: root,
    typeRoots: [join(root, 'node_modules/@types')],
  };
  writeFileSync(join(folder, 'tsconfig.json'), JSON.stringify({ compilerOptions, include: ['*.ts'] }));
  assert.ok(examples.length >= 8);
  run(process.execPath, [join(root, 'node_modules/typescript/bin/tsc'), '-p', folder]);
});

examples.forEach((code, i) => {
  test(`example ${i + 1} runs: ${/import \{ (.*?) \}/.exec(code)![1]}`, () => run(process.execPath, ['--no-warnings', `example${i}.ts`]));
});
