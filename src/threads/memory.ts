/**
 * Memory that all threads see. Engines leave it out of their count when they look for garbage, and every
 * thread that got some holds on to it. So all of it belongs to this module, which hands out the same
 * pieces again and again. Whatever has to last stands in ordinary memory.
 */
import type { WasmMemory } from '../math/wasm.ts';

interface Piece {
  readonly buffer: SharedArrayBuffer;
  /** Set when a kernel can work on it. */
  readonly memory: WasmMemory | null;
}

/** Tells that the work cannot go on with several threads. */
export class Interrupted extends Error {}

/** Smallest piece. */
const LEAST = 4096;
/** Largest piece, in whole pages. Node hands sizes and places to other threads with 32 bits, so theirs would be wrong beyond. */
const MOST = 2 ** 32 - 65536;
/** How much larger than needed a piece may be. */
const SLACK = 8;
/** Things kept at first: values and bins of the training data, and values of another data set. */
const KEPT = 3;

let free: Piece[] = [];
/** Number of the running work, which goes on using what it has seen. */
let work = 0;
let current: Lease | null = null;
/** What is kept, the latest use last. */
let kept: Kept<unknown>[] = [];
let most = KEPT;

type Make = (size: number) => Piece | null;

/** Makes a piece, or returns null where there is none of this size. */
function create(size: number, make: Make): Piece | null {
  const { Buffer: ordinary } = globalThis as { Buffer?: { allocUnsafeSlow(bytes: number): object } };
  try {
    const piece = make(size);
    if (piece === null || 'Bun' in globalThis) return piece;
    // V8 counts this ordinary memory, which nobody touches, in place of the piece.
    return Object.assign(piece, { ballast: ordinary?.allocUnsafeSlow(Math.min(size, 2 ** 30)) });
  } catch {
    return null;
  }
}

/** Pieces that come back together. */
class Lease {
  private readonly pieces: Piece[] = [];
  private readonly prepare: () => void;

  /** Calls `prepare` before the first piece. */
  constructor(prepare: () => void = () => {}) {
    this.prepare = prepare;
  }

  get empty(): boolean {
    return this.pieces.length === 0;
  }

  /** Finds the smallest piece that is free, or makes one. Its content is left from earlier work. */
  take(bytes: number, make: Make, kernel: boolean): Piece | null {
    if (this.empty) this.prepare();
    let best: Piece | null = null;
    for (const p of free) {
      const size = p.buffer.byteLength;
      if ((p.memory !== null) !== kernel || size < bytes || size > SLACK * Math.max(bytes, LEAST)) continue;
      if (best === null || size < best.buffer.byteLength) best = p;
    }
    if (best !== null) free.splice(free.indexOf(best), 1);
    else {
      // Pages that nobody touches cost nothing, and with powers of two there are few sizes.
      best = create(Math.min(MOST, 2 ** Math.ceil(Math.log2(Math.max(bytes, LEAST)))), make) ?? create(bytes, make);
      if (best === null) return null;
    }
    this.pieces.push(best);
    return best;
  }

  /** New memory belongs to this lease while `work` runs. */
  during<T>(work: () => T): T {
    const before = current;
    current = this;
    try {
      return work();
    } finally {
      current = before;
    }
  }

  end(): void {
    free.push(...this.pieces.splice(0));
  }
}

/** Runs `work`, whose shared memory is free again afterwards. */
export function scoped<T>(run: () => T): T {
  if (current === null) ++work;
  const lease = new Lease();
  try {
    return lease.during(run);
  } finally {
    lease.end();
  }
}

/** The lease that new memory belongs to. */
export const room = (): Pick<Lease, 'during'> => current!;

/** Gives up all memory that no running work has. */
export function clear(): void {
  free = [];
  most = KEPT;
  for (const k of kept.splice(0)) k.forget();
}

/** Something in shared memory that lasts until others need the room. Then it is made anew for its next use. */
export class Kept<T> {
  private value: T | null = null;
  private lease: Lease | null = null;
  private latest = 0;
  private evicted = false;

  /** The thing itself, made by `make` when there is none or when it does not fit. */
  get(make: () => T, fits: (value: T) => boolean = () => true): T {
    if (this.value !== null && !fits(this.value)) this.drop();
    if (this.value !== null) {
      const i = kept.indexOf(this);
      if (i >= 0) kept.push(...kept.splice(i, 1));
      this.latest = work;
      return this.value;
    }
    const lease = new Lease(() => this.makeRoom());
    try {
      this.value = lease.during(make);
    } catch (e) {
      lease.end();
      throw e;
    }
    this.latest = work;
    // Ordinary memory needs no care.
    if (lease.empty) return this.value;
    this.lease = lease;
    kept.push(this);
    return this.value;
  }

  /** Drops those that nobody has used for the longest time. */
  private makeRoom(): void {
    // This one went too early, so there should be room for more. New things take it back in a few steps.
    if (this.evicted) ++most;
    else if (kept.length >= most) most -= Math.ceil((most - KEPT) / 2);
    this.evicted = false;
    for (const k of kept.filter((k) => k.latest !== work).slice(0, Math.max(0, kept.length - most + 1))) {
      k.drop();
      k.evicted = true;
    }
  }

  /** Lets go of it and returns what it was. */
  drop(): T | null {
    const { value } = this;
    this.lease?.end();
    if (this.lease !== null) kept = kept.filter((k) => k !== this);
    this.forget();
    return value;
  }

  /** @internal */
  forget(): void {
    this.value = this.lease = null;
  }
}

/** New memory that all threads see, with any content. */
export function share(bytes: number): SharedArrayBuffer {
  if (bytes > MOST) throw new Interrupted('Several threads share arrays of up to 4 GB.');
  const piece = current!.take(bytes, (size) => ({ buffer: new SharedArrayBuffer(size), memory: null }), false);
  if (piece === null) throw new Interrupted('There is too little memory for more threads.');
  return piece.buffer;
}

/** The same for a kernel, with zeros or any content. Returns null where there is none of this size. */
export function shareKernel(bytes: number, make: (bytes: number) => WasmMemory | null): WasmMemory | null {
  if (bytes > MOST) return null;
  const piece: Make = (size) => {
    const memory = make(size);
    return memory === null ? null : { buffer: memory.buffer as unknown as SharedArrayBuffer, memory };
  };
  return current!.take(bytes, piece, true)?.memory ?? null;
}

export const sharedFloat64 = (n: number): Float64Array => new Float64Array(share(8 * n), 0, n);
export const sharedFloat32 = (n: number): Float32Array => new Float32Array(share(4 * n), 0, n);
export const sharedInt32 = (n: number): Int32Array => new Int32Array(share(4 * n), 0, n);
export const sharedUint32 = (n: number): Uint32Array => new Uint32Array(share(4 * n), 0, n);
export const sharedUint8 = (n: number): Uint8Array => new Uint8Array(share(n), 0, n);

/** Whether other threads can see these numbers. */
export const isShared = (a: ArrayBufferView): boolean =>
  typeof SharedArrayBuffer !== 'undefined' && (a.buffer as unknown) instanceof SharedArrayBuffer && a.buffer.byteLength <= MOST;

export type Numbers = Float32Array | Float64Array | Int32Array | Uint32Array | Uint16Array | Uint8Array;

/** The same numbers where other threads see them, copied unless they are there already. */
export function toShared<T extends Numbers>(a: T): T {
  if (isShared(a)) return a;
  const out = new (a.constructor as new (buffer: SharedArrayBuffer, offset: number, length: number) => T)(share(a.byteLength), 0, a.length);
  out.set(a);
  return out;
}

/** The same object with all of its arrays in shared memory. */
export function allShared<T extends object>(input: T): T {
  const entries = Object.entries(input).map(([key, v]: [string, unknown]) => {
    if (ArrayBuffer.isView(v)) return [key, toShared(v as Numbers)];
    return [key, typeof v === 'object' && v !== null ? allShared(v) : v];
  });
  return Object.fromEntries(entries) as T;
}
