/** The part of Node in use, which other platforms may lack. */
export interface Port {
  postMessage(value: unknown): void;
  unref(): void;
  close(): void;
}
export interface WorkerThread {
  on(event: string, listener: (value: unknown) => void): void;
  terminate(): Promise<unknown>;
  unref(): void;
}
interface WorkerThreads {
  readonly Worker: new (url: object, options: object) => WorkerThread;
  readonly MessageChannel: new () => { readonly port1: Port; readonly port2: Port };
  readonly workerData: unknown;
  readonly parentPort: Port | null;
  receiveMessageOnPort(port: Port): { readonly message: unknown } | undefined;
}

function builtin<T>(name: string): T | null {
  const { process } = globalThis as { process?: { getBuiltinModule?: (name: string) => T | undefined } };
  return process?.getBuiltinModule?.(name) ?? null;
}

/** Null as well in Deno, where every message with shared memory takes 50 milliseconds. */
export const workerThreads = (): WorkerThreads | null => ('Deno' in globalThis ? null : builtin<WorkerThreads>('node:worker_threads'));

let known = 0;
/** Number of threads that can run at the same time. */
export const cores = (): number => (known ||= builtin<{ availableParallelism(): number }>('node:os')?.availableParallelism() ?? 1);
