/** Delivery of non-fatal notices. */
import { invalidParam } from './errors.ts';

/** Receives the text of a warning. */
export type WarningHandler = (message: string) => void;

let handler: WarningHandler | null = (message) => console.warn(`[xgboost-typescript] ${message}`);

/** Replaces the function that receives warnings. `null` silences them. Returns the previous one. */
export function setWarningHandler(next: WarningHandler | null): WarningHandler | null {
  if (next !== null && typeof next !== 'function') throw invalidParam('`setWarningHandler` takes a function that receives the text, or `null`.');
  const previous = handler;
  handler = next;
  return previous;
}

export function warn(message: string): void {
  handler?.(message);
}
