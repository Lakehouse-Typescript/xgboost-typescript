/**
 * Entry of the thread that starts the workers and sees them end. The main thread waits for them without
 * looking at events, so it would never hear of a worker that ends in the middle of a unit. This thread does
 * nothing else, so that it outlives them.
 */
import { workerThreads, type WorkerThread } from './node.ts';
import { DONE, LOST, type Crew, type Start } from './pool.ts';

const api = workerThreads()!;
const { control, ports, worker: url } = api.workerData as Crew;

const running = new Set<WorkerThread>();

/** Tells the main thread that it is alone, once nobody else writes to its memory. */
function stop(): void {
  for (const worker of running) void worker.terminate();
  if (running.size > 0) return;
  Atomics.store(control, LOST, 1);
  // Another number, so that nobody goes to sleep on the old one.
  Atomics.add(control, DONE, 1);
  Atomics.notify(control, DONE);
}

const report = (e: unknown): void => api.parentPort!.postMessage((e as Error).message);
try {
  ports.forEach((port, i) => {
    const worker = new api.Worker(new URL(url), { workerData: { control, port, thread: i + 1 } satisfies Start, transferList: [port], execArgv: [] });
    running.add(worker);
    worker.on('error', report);
    worker.on('exit', () => {
      running.delete(worker);
      stop();
    });
  });
} catch (e) {
  report(e);
  stop();
}
