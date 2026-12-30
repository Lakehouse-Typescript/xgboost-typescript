/**
 * Just enough of an assembler for the small WebAssembly kernels. They speed up loops that also exist in
 * JavaScript and give the same bits. {@link compile} returns null where WebAssembly is missing or
 * forbidden, and the loops do the work.
 */
export const I32 = 0x7f;
export const F32 = 0x7d;
export const V128 = 0x7b;

/** Unsigned integer in the variable length format of WebAssembly. */
function leb(v: number): number[] {
  return v < 128 ? [v] : [(v & 127) | 128, ...leb(v >>> 7)];
}
function signedLeb(v: number): number[] {
  return v >= -64 && v < 64 ? [v & 127] : [(v & 127) | 128, ...signedLeb(v >> 7)];
}

const memory = (code: number[], align: number) => (offset = 0): number[] => [...code, align, ...leb(offset)];
const simd = (code: number): number[] => [0xfd, ...leb(code)];

export const get = (local: number): number[] => [0x20, local];
export const set = (local: number): number[] => [0x21, local];
export const tee = (local: number): number[] => [0x22, local];
export const i32 = {
  constant: (v: number): number[] => [0x41, ...signedLeb(v)],
  load: memory([0x28], 2),
  store: memory([0x36], 2),
  loadU8: memory([0x2d], 0),
  loadU16: memory([0x2f], 1),
  add: [0x6a],
  sub: [0x6b],
  and: [0x71],
  or: [0x72],
  xor: [0x73],
  shiftLeft: [0x74],
  /** Fills with zeros. */
  shiftRight: [0x76],
  /** Compares without signs. */
  less: [0x49],
  /** Whole part of a single precision number, or the closest integer to numbers out of range. */
  fromF32: [0xfc, 0x00],
  reinterpretF32: [0xbc],
};
/** Moves eight bytes as they are. */
export const i64 = {
  load: memory([0x29], 3),
  store: memory([0x37], 3),
};
export const f32 = {
  constant: (v: number): number[] => [0x43, ...new Uint8Array(Float32Array.of(v).buffer)],
  less: [0x5d],
  notEqual: [0x5c],
  floor: [0x8e],
  load: memory([0x2a], 2),
  store: memory([0x38], 2),
  add: [0x92],
  mul: [0x94],
};
export const v128 = {
  load: memory(simd(0x00), 3),
  store: memory(simd(0x0b), 3),
  /** Two single precision numbers. */
  loadPair: memory(simd(0x5d), 2),
  /** One single precision number in all lanes. */
  loadSplat: memory(simd(0x09), 2),
  constant: (v: Float32Array): number[] => [...simd(0x0c), ...new Uint8Array(v.buffer, v.byteOffset, 16)],
  lane: (i: number): number[] => [...simd(0x1f), i],
  promote: simd(0x5f),
  splatF32: simd(0x13),
  /** Puts a single precision number into one lane. */
  replaceF32: (lane: number): number[] => [...simd(0x20), lane],
  /** Picks four single precision numbers out of the eight of two values. */
  words: (...from: readonly [number, number, number, number]): number[] => [...simd(0x0d), ...from.flatMap((w) => [4 * w, 4 * w + 1, 4 * w + 2, 4 * w + 3])],
  equalF32: simd(0x41),
  lessF32: simd(0x43),
  /** The first value without the bits of the second. */
  andNot: simd(0x4f),
  /** Bits of the first of two values where the third has a bit, else of the second. */
  select: simd(0x52),
  addF64: simd(0xf0),
  addF32: simd(0xe4),
  mulF32: simd(0xe6),
  divF32: simd(0xe7),
};
export const LOOP = [0x03, 0x40];
export const IF = [0x04, 0x40];
export const ELSE = [0x05];
/** Keeps the first of two values when the condition on top is not 0, else the second. */
export const SELECT = [0x1b];
export const END = [0x0b];
export const branchIf = (depth: number): number[] => [0x0d, depth];

const list = (items: readonly number[][]): number[] => [...leb(items.length), ...items.flat()];
const sized = (bytes: number[]): number[] => [...leb(bytes.length), ...bytes];
const section = (id: number, bytes: number[]): number[] => [id, ...sized(bytes)];
const text = (s: string): number[] => sized([...s].map((c) => c.charCodeAt(0)));

export interface WasmFunction {
  readonly name: string;
  readonly params: readonly number[];
  /** Type of the result, if there is one. */
  readonly result?: number;
  /** Number and type of the locals after the parameters. */
  readonly locals: readonly (readonly [count: number, type: number])[];
  readonly code: readonly number[][];
}

export interface WasmMemory {
  readonly buffer: ArrayBuffer;
}

/** The part of the WebAssembly API in use, which the types of ECMAScript leave out. */
interface WasmApi {
  Module: new (bytes: Uint8Array<ArrayBuffer>) => object;
  Memory: new (size: { initial: number; maximum?: number; shared?: boolean }) => WasmMemory;
  Instance: new (module: object, imports: object) => { readonly exports: object };
}

const PAGE = 65536;
/** Pages of the largest memory. */
const MOST_PAGES = 65536;

function assemble(functions: readonly WasmFunction[], shared: boolean): Uint8Array<ArrayBuffer> {
  const limits = shared ? [0x03, 1, ...leb(MOST_PAGES)] : [0x00, 1];
  return Uint8Array.from([
    ...[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
    ...section(1, list(functions.map((f) => [0x60, ...list(f.params.map((p) => [p])), ...list(f.result === undefined ? [] : [[f.result]])]))),
    ...section(2, list([[...text('js'), ...text('memory'), 0x02, ...limits]])),
    ...section(3, list(functions.map((_, i) => leb(i)))),
    ...section(7, list(functions.map((f, i) => [...text(f.name), 0x00, ...leb(i)]))),
    ...section(10, list(functions.map((f) => sized([...list(f.locals.map(([n, type]) => [...leb(n), type])), ...f.code.flat(), ...END])))),
  ]);
}

/** Creates an instance with a memory of its own. */
export type Instantiate<Exports> = (bytes: number) => { readonly calls: Exports; readonly buffer: ArrayBuffer } | null;

/** Compiles functions on first use. */
export function compile<Exports extends object>(functions: () => readonly WasmFunction[]): Instantiate<Exports> {
  let module: object | null | undefined;
  return (bytes) => {
    const wasm = (globalThis as { WebAssembly?: WasmApi }).WebAssembly;
    if (wasm === undefined || module === null) return null;
    try {
      module ??= new wasm.Module(assemble(functions(), false));
    } catch {
      module = null;
      return null;
    }
    try {
      const own = new wasm.Memory({ initial: Math.ceil(bytes / PAGE) });
      return { calls: new wasm.Instance(module, { js: { memory: own } }).exports as Exports, buffer: own.buffer };
    } catch {
      return null;
    }
  };
}

/** Functions on a memory that several threads can use at once. */
export interface SharedKernels<Exports> {
  /** Returns null where shared memory of this size is unavailable. */
  memory(bytes: number): WasmMemory | null;
  /** Makes the functions work on a memory, which may come from another thread. */
  attach(memory: WasmMemory): Exports;
}

/** The counterpart of {@link compile} for memory that threads share. */
export function compileShared<Exports extends object>(functions: () => readonly WasmFunction[]): SharedKernels<Exports> {
  let module: object | undefined;
  const api = (): WasmApi | undefined => (globalThis as { WebAssembly?: WasmApi }).WebAssembly;
  return {
    memory(bytes) {
      const pages = Math.ceil(bytes / PAGE);
      const wasm = api();
      if (wasm === undefined || pages > MOST_PAGES) return null;
      try {
        module ??= new wasm.Module(assemble(functions(), true));
        return new wasm.Memory({ initial: pages, maximum: pages, shared: true });
      } catch {
        return null;
      }
    },
    attach(memory) {
      const wasm = api()!;
      module ??= new wasm.Module(assemble(functions(), true));
      return new wasm.Instance(module, { js: { memory } }).exports as Exports;
    },
  };
}

/** Returns the latest instance as long as its memory is large enough, for work that is done before the next call. */
export function reuse<Exports>(instantiate: Instantiate<Exports>): Instantiate<Exports> {
  let latest: ReturnType<Instantiate<Exports>> = null;
  return (bytes) => {
    const available = (globalThis as { WebAssembly?: WasmApi }).WebAssembly !== undefined;
    if (latest === null || !available || latest.buffer.byteLength < bytes) latest = instantiate(2 * bytes);
    return latest;
  };
}
