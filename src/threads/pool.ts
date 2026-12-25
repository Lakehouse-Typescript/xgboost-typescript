/**
 * Spreads loops over worker threads. The units of a loop run in any order and write to places of their
 * own, so the result does not depend on the number of threads. The calling thread takes units as well
 * and never waits for a worker that has not started one: where workers are slow to start, or cannot
 * start at all, it simply does everything itself.
 */
import { XGBoostError } from '../errors.ts';
import { warn } from '../warnings.ts';
import { clear, Interrupted, scoped } from './memory.ts';
import { cores, workerThreads, type Port, type WorkerThread } from './node.ts';

/** A family of loops over the same data. */
export interface Kind<Raw extends object, Own> {
  /** Place in the list `KINDS`, by which a worker finds it. */
  readonly id: number;
  /** Prepares the data once per thread. Large arrays in `raw` and all that units write to have to be shared memory. */
  attach(raw: Raw, thread: number): Own;
  /** Runs one unit of the loop `op`. */
  run(own: Own, op: number, unit: number): void;
}

/** Numbers all threads see. */
export const LEFT = 0;
export const DONE = 1;
export const UNITS = 2;
export const OP = 3;
export const VERSION = 4;
/** Set when a unit of the loop has failed. */
export const FAILED = 5;
/** Changes with every loop, which wakes sleeping workers. */
export const SIGNAL = 6;
/** Set for good when a worker has ended, whose unit would never be done, and all others with it. */
export const LOST = 7;
const NUMBERS = 8;

/** What a worker receives before the first unit that needs it. */
export interface Delivery {
  readonly version: number;
  /** Place in `KINDS`. */
  readonly kind: number;
  readonly raw: object;
}
/** What a worker gets from the start. */
export interface Start {
  readonly control: Int32Array;
  readonly port: Port;
  readonly thread: number;
}
/** What the thread that starts the workers gets. */
export interface Crew {
  readonly control: Int32Array;
  readonly ports: readonly Port[];
  /** File of the workers. */
  readonly worker: string;
}

/** Tests change these numbers of the calling thread. */
export const limits = {
  /** Smallest number of cells worth a kernel. */
  kernel: 1 << 14,
  /** Smallest number of cells worth other threads. */
  threads: 1 << 18,
  /** Smallest number of cells worth sharing a single loop of a tree. */
  loop: 1 << 15,
  /** Rows of a unit. */
  rows: 1 << 13,
  /** Weight of the time in which threads prepare themselves for predictions. */
  prepare: 1,
  /** Most threads, or 0 for the number of cores. */
  most: 0,
  /** Milliseconds that others could have taken over until they start for smaller data as well. */
  patience: 300,
  /** Milliseconds that sharing a work costs. */
  sharing: 3,
  /** Milliseconds after which idle workers end. */
  idle: 5000,
  /** Milliseconds until others get a chance after a worker has ended. */
  pause: 60_000,
};

/** Most threads when the setting leaves the number open, and how much more work they have to have before they start. */
const MOST_UNASKED = 8;
const UNASKED = 4;
/** How much more work has to be there when it does not repeat. */
const ONCE = 32;
const SPINS = 2000;

const ENDED = 'A worker thread has ended.';

class Team {
  private readonly control = new Int32Array(new SharedArrayBuffer(4 * NUMBERS));
  private readonly ports: Port[] = [];
  private readonly chief: WorkerThread;
  private readonly api: Api;
  private version = 0;
  /** Data the workers have. */
  private raw: object | null = null;

  constructor(size: number, file: (name: string) => string, api: Api) {
    this.api = api;
    // Fails here where threads must not wait.
    Atomics.wait(this.control, SIGNAL, 0, 0);
    const far: Port[] = [];
    for (let thread = 1; thread < size; ++thread) {
      const { port1, port2 } = new api.MessageChannel();
      port1.unref();
      this.ports.push(port1);
      far.push(port2);
    }
    const crew: Crew = { control: this.control, ports: far, worker: file('worker') };
    this.chief = new api.Worker(new URL(file('chief')), { workerData: crew, transferList: far, execArgv: [] });
    this.chief.on('error', (e) => this.lose((e as Error).message));
    this.chief.on('message', (message) => this.lose(message as string));
    this.chief.unref();
  }

  private deliver(kind: number, raw: object): void {
    // A new number every time, also when a delivery fails halfway.
    const version = ++this.version;
    const delivery: Delivery = { version, kind, raw };
    try {
      for (const port of this.ports) port.postMessage(delivery);
    } catch (e) {
      throw new Interrupted((e as Error).message);
    }
    Atomics.store(this.control, VERSION, version);
    this.raw = raw;
  }

  run<Raw extends object, Own>(kind: Kind<Raw, Own>, raw: Raw, own: Own, op: number, units: number): void {
    const { control } = this;
    if (raw !== this.raw) this.deliver(kind.id, raw);
    control[UNITS] = units;
    control[OP] = op;
    Atomics.store(control, FAILED, 0);
    Atomics.store(control, DONE, 0);
    Atomics.store(control, LEFT, units);
    Atomics.add(control, SIGNAL, 1);
    Atomics.notify(control, SIGNAL);
    let reason: string | null = null;
    for (let unit = claim(control); unit >= 0; unit = claim(control)) {
      try {
        kind.run(own, op, unit);
      } catch (e) {
        reason ??= (e as Error).message;
      }
      Atomics.add(control, DONE, 1);
    }
    for (let i = 0; ; ++i) {
      const done = Atomics.load(control, DONE);
      if (Atomics.load(control, LOST) === 1) {
        this.lose(ENDED);
        throw new Interrupted(ENDED);
      }
      if (done === units) break;
      if (i > SPINS) Atomics.wait(control, DONE, done);
    }
    if (Atomics.load(control, FAILED) === 1) {
      for (const port of this.ports) {
        for (let m = this.api.receiveMessageOnPort(port); m !== undefined; m = this.api.receiveMessageOnPort(port)) reason ??= m.message as string;
      }
      reason ??= 'A unit has failed.';
    }
    if (reason !== null) throw new Interrupted(reason);
  }

  /** A team that is no longer needed is no loss. */
  private lose(reason: string): void {
    if ([...teams.values()].includes(this)) giveUp(reason);
  }

  /** Forgets the data of the latest loop. */
  rest(): void {
    this.raw = null;
  }

  end(): void {
    void this.chief.terminate();
    for (const port of this.ports) port.close();
  }
}

/** Takes the next unit of the current loop, or returns -1. */
export function claim(control: Int32Array): number {
  for (;;) {
    const left = Atomics.load(control, LEFT);
    if (left === 0) return -1;
    // What the unit is about stays in place until it is done.
    if (Atomics.compareExchange(control, LEFT, left, left - 1) === left) return control[UNITS]! - left;
  }
}

type Api = NonNullable<ReturnType<typeof workerThreads>>;

/** Threads that the running work can have. It stays the same until the work is done. */
interface Plan {
  readonly size: number;
  /** Whether the caller asked for this number. */
  readonly asked: boolean;
  /** Whether they were there from the start, or should have been. */
  readonly ready: boolean;
}
const ALONE: Plan = { size: 1, asked: false, ready: false };

let plan = ALONE;
/** Depth of works inside of others. */
let depth = 0;
/** Teams by number of threads. */
const teams = new Map<number, Team>();
/** Data of the latest loop, and what the calling thread made of it. */
let latest: object | null = null;
let own: unknown = null;
/** Whether the running work had other threads. */
let together = false;
/** Whether it could have used them, and the time they could have taken over lately. */
let missed = false;
let alone = { time: 0, end: 0 };
/** Why there are no workers, whether anybody knows, and when to try again. */
let refused: { readonly reason: string; told: boolean; readonly until: number } | null = null;
let timer: unknown;

/** Number of threads for a setting of `nthread`. */
function count(nthread: number): number {
  const most = limits.most || cores();
  if (nthread === 0) return Math.min(most, MOST_UNASKED);
  return nthread < 0 ? most : Math.min(most, nthread);
}

/** Ends all workers and gives up the memory they have seen. */
function disband(): void {
  for (const team of teams.values()) team.end();
  teams.clear();
  clear();
}

function refuse(reason: string, pause = Infinity): void {
  refused = { reason, told: false, until: Date.now() + pause };
}

function tell(): void {
  if (refused === null || refused.told) return;
  refused.told = true;
  warn(`One thread does the work: ${refused.reason}`);
}

/** Goes on with one thread for a while. */
function giveUp(reason: string): void {
  if (refused !== null) return;
  refuse(reason, limits.pause);
  disband();
  tell();
}

/** Finds files next to this one. Null when this module is no longer a file of its own but part of a bundle. */
function neighbours(): ((name: string) => string) | null {
  const own = /\/threads\/pool(\.[jt]s)$/;
  const { url } = import.meta;
  return typeof url === 'string' && own.test(url) ? (name) => url.replace(own, `/threads/${name}$1`) : null;
}

/** Makes a team of this size or notes why there is none. */
function gather(size: number): void {
  const api = workerThreads();
  const file = neighbours();
  if (api === null || typeof SharedArrayBuffer === 'undefined') refuse('`nthread` works in Node and Bun.');
  else if (file === null) refuse('`nthread` works when xgboost-typescript stays outside of the bundle.');
  else {
    try {
      teams.set(size, new Team(size, file, api));
    } catch (e) {
      giveUp((e as Error).message);
    }
  }
}

/**
 * Runs `work`, whose loops may use as many threads as the setting `nthread` allows: 0 leaves the number
 * open, negative numbers stand for all cores.
 */
export function withThreads<T>(nthread: number, work: () => T): T {
  const outer = plan;
  const size = count(nthread);
  const begin = Date.now();
  if (begin - alone.end > limits.idle) alone.time = 0;
  plan = { size, asked: nthread !== 0, ready: teams.has(size) || alone.time > limits.patience };
  ++depth;
  try {
    return scoped(work);
  } finally {
    plan = outer;
    if (--depth === 0) letGo(begin);
  }
}

/**
 * Runs `step`, and once more on one thread when others could not finish it. So its first run must leave
 * everything as it was, or `restore` has to see to that.
 */
export function reliably<T>(step: () => T, restore?: () => void): T {
  try {
    return step();
  } catch (e) {
    // Several threads need more memory, which can run out in any place.
    const reason = e instanceof XGBoostError ? e.cause : e;
    if (!(reason instanceof Interrupted || (reason instanceof RangeError && plan.size > 1))) throw e;
    restore?.();
    const outer = plan;
    plan = ALONE;
    // From here on the step uses ordinary memory, and nobody else holds on to the other one.
    disband();
    try {
      const out = step();
      // The others are to blame. Otherwise the step has told the caller what is wrong.
      giveUp(reason.message);
      return out;
    } finally {
      plan = outer;
    }
  }
}

/** Forgets the data of the work that is done, and lets workers end when there is no more for a while. */
function letGo(begin: number): void {
  latest = own = null;
  if (missed) {
    const end = Date.now();
    alone = { time: alone.time + Math.max(0, end - begin - limits.sharing), end };
    missed = false;
  }
  if (!together) return;
  together = false;
  clearTimeout(timer as number);
  for (const team of teams.values()) team.rest();
  timer = setTimeout(disband, limits.idle);
  (timer as { unref?: () => void }).unref?.();
}

/**
 * Threads for the work at hand, given the number of cells it visits. They start when first needed, for
 * work that is done only `once` later than for rounds of training.
 */
export function threads(cells: number, once = false): number {
  const { size, asked, ready } = plan;
  if (size === 1 || cells < limits.threads) return 1;
  if (!ready && cells < limits.threads * (asked ? 1 : UNASKED) * (once ? ONCE : 1)) {
    missed = true;
    return 1;
  }
  if (refused !== null && Date.now() > refused.until) refused = null;
  if (refused === null && !teams.has(size)) gather(size);
  if (refused === null) together = true;
  else if (asked) tell();
  return refused === null ? size : 1;
}

/** Runs all units of a loop on so many threads. Throws when a unit fails, after all others are done. */
export function parallel<Raw extends object, Own>(kind: Kind<Raw, Own>, raw: Raw, op: number, units: number, size: number): void {
  if (raw !== latest) {
    latest = null;
    own = kind.attach(raw, 0);
    latest = raw;
  }
  const team = size > 1 && units > 1 ? teams.get(size) : undefined;
  if (team !== undefined) return team.run(kind, raw, own as Own, op, units);
  for (let unit = 0; unit < units; ++unit) kind.run(own as Own, op, unit);
}
