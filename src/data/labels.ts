import { invalidData } from '../errors.ts';

// DMatrix copies incoming labels and replaces the array on set(). Reuse a
// successful check across rounds and metrics only for the same class count.
const checkedClasses = new WeakMap<Float32Array, number>();

/** Multiclass targets are indices into a row of class scores. */
export function checkClassLabels(labels: Float32Array, classes: number, name: string): void {
  if (checkedClasses.get(labels) === classes) {
    return;
  }
  for (let i = 0; i < labels.length; ++i) {
    const y = labels[i]!;
    if (!Number.isInteger(y) || y < 0 || y >= classes) {
      throw invalidData(`Labels must be integers from 0 to ${classes - 1} for \`${name}\`. Found ${y}.`);
    }
  }
  checkedClasses.set(labels, classes);
}
