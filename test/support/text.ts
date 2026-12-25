/** Helpers shared by the comparisons with recorded runs. */

/** Parses JSON written by Python, which allows `NaN` and `Infinity` outside of strings. */
export function parsePython(line: string): any {
  try {
    return JSON.parse(line);
  } catch {
    const fixed = line.replace(/("[^"\\]*(?:\\.[^"\\]*)*")|(-?)(NaN|Infinity)/g, (_, text, sign, name) =>
      text ?? (name === 'NaN' ? '"nan"' : `"${sign}inf"`),
    );
    return JSON.parse(fixed);
  }
}

/** A recorded case as it would look like with so many threads. They change nothing but the setting itself. */
export function parseCase(line: string, threads = 1): any {
  return parsePython(threads === 1 ? line : line.replace(/((?:nthread|n_jobs)\W+)1\b/g, `$1${threads}`));
}

/** Numbers outside the range of JSON are recorded as text. */
export function toNumber(v: number | string): number {
  if (typeof v === 'number') return v;
  return v === 'inf' ? Infinity : v === '-inf' ? -Infinity : NaN;
}

export function bytes(base64: string): Uint8Array {
  return Uint8Array.from(Buffer.from(base64, 'base64'));
}

export function floats(base64: string): Float32Array;
export function floats(base64: string | null | undefined): Float32Array | null;
export function floats(base64: string | null | undefined): Float32Array | null {
  return base64 == null ? null : new Float32Array(bytes(base64).buffer as ArrayBuffer);
}

/** `printf("%.17f")`, which rounds halves to even. */
export function fixed17(v: number): string {
  if (Number.isNaN(v)) return 'nan';
  if (!Number.isFinite(v)) return v > 0 ? 'inf' : '-inf';
  if (Math.abs(v) >= 1e21) return `${BigInt(v)}.${'0'.repeat(17)}`;
  const all = v.toFixed(100);
  const at = all.indexOf('.') + 18;
  const tie = /^50*$/.test(all.slice(at)) && '02468'.includes(all[at - 1]!);
  return tie ? all.slice(0, at) : v.toFixed(17);
}

/** Collects the differences of one case. */
export class Differences {
  readonly list: string[] = [];

  text(what: string, got: string | undefined, want: string): void {
    if (got === want) return;
    if (got === undefined) return void this.list.push(`${what}: missing`);
    let at = 0;
    while (at < got.length && got[at] === want[at]) ++at;
    const near = (s: string) => JSON.stringify(s.slice(Math.max(0, at - 60), at + 60));
    this.list.push(`${what} differs at ${at}: got ${near(got)}, expected ${near(want)}`);
  }

  json(what: string, got: unknown, want: unknown): void {
    // Numbers that JSON lacks have the spelling of `parsePython`.
    const spell = (_: string, v: unknown): unknown =>
      typeof v !== 'number' || Number.isFinite(v) ? v : Number.isNaN(v) ? 'nan' : v > 0 ? 'inf' : '-inf';
    this.text(what, JSON.stringify(got, spell) ?? 'undefined', JSON.stringify(want, spell) ?? 'undefined');
  }

  /** Compares all bits, apart from the sign of zeros. */
  numbers(what: string, got: ArrayLike<number>, want: ArrayLike<number>): void {
    if (got.length !== want.length) {
      this.list.push(`${what} has ${got.length} values, expected ${want.length}`);
      return;
    }
    for (let i = 0; i < want.length; ++i) {
      if (Object.is(got[i]! + 0, want[i]! + 0)) continue;
      this.list.push(`${what}[${i}] is ${got[i]}, expected ${want[i]}`);
      return;
    }
  }

  /** Runs one step and records whatever it throws. */
  step(what: string, run: () => void): void {
    try {
      run();
    } catch (e) {
      this.list.push(`${what} threw ${(e as Error).stack?.split('\n').slice(0, 4).join(' | ')}`);
    }
  }
}
