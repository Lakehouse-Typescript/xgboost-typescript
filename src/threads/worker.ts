/** Entry of a worker thread, which takes units of the loops of the main thread until it is ended. */
import { KINDS } from './kinds.ts';
import { workerThreads } from './node.ts';
import { claim, DONE, FAILED, OP, SIGNAL, UNITS, VERSION, type Delivery, type Kind, type Start } from './pool.ts';

const api = workerThreads()!;
const { control, port, thread } = api.workerData as Start;
/** Loops without a unit before a worker goes to sleep. */
const SPINS = 10_000;

let version = 0;
let kind: Kind<object, unknown> | null = null;
let own: unknown = null;
let failure: unknown = null;

/** Receives everything up to the current version. */
function catchUp(): void {
  const wanted = Atomics.load(control, VERSION);
  let latest: Delivery | null = null;
  while (version < wanted) {
    latest = api.receiveMessageOnPort(port)!.message as Delivery;
    version = latest.version;
  }
  if (latest === null) return;
  own = failure = null;
  kind = KINDS[latest.kind]!;
  try {
    own = kind.attach(latest.raw, thread);
  } catch (e) {
    // The units fail.
    failure = e;
  }
}

for (let idle = 0; ; ) {
  const signal = Atomics.load(control, SIGNAL);
  // Nobody has to wait for a thread that prepares itself before it takes a unit.
  catchUp();
  const unit = claim(control);
  if (unit < 0) {
    if (++idle > SPINS) {
      Atomics.wait(control, SIGNAL, signal);
      idle = 0;
    }
    continue;
  }
  idle = 0;
  try {
    // The unit can belong to data that has just arrived.
    catchUp();
    if (failure !== null) throw failure;
    kind!.run(own, control[OP]!, unit);
  } catch (e) {
    port.postMessage((e as Error).message);
    Atomics.store(control, FAILED, 1);
  }
  if (Atomics.add(control, DONE, 1) + 1 === control[UNITS]!) Atomics.notify(control, DONE);
}
