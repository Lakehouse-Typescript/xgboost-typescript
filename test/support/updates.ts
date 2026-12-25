/** Replays the runs of `reference/updates.py`. */
import { DMatrix, fromPythonParams, train } from '../../src/index.ts';
import { bytes, Differences, floats } from './text.ts';

export function compareUpdates(c: any): { differences: string[]; bothFailed: boolean } {
  const out = new Differences();
  const x = floats(c.x as string);
  const cols = x.length / c.rows;
  const matrix = (label: string) => new DMatrix({ data: x, shape: [c.rows, cols] }, { label: floats(label) });
  let failed = '';
  try {
    let data = matrix(c.y);
    let { booster } = train(fromPythonParams(c.params), data, { numBoostRound: c.rounds });
    if (c.update) {
      data = matrix(c.label);
      const params = fromPythonParams({ ...c.params, ...c.update });
      ({ booster } = train(params, data, { numBoostRound: c.rounds, xgbModel: booster }));
    }
    if (c.model) {
      out.numbers('model', booster.save(), bytes(c.model));
      const values = [booster.predict(data)];
      if (c.kind === 'dropout') {
        const rows = Math.floor(c.rows / 2);
        const part = new DMatrix({ data: x.subarray(0, rows * cols), shape: [rows, cols] });
        values.push(
          booster.predict(part, { training: true }),
          booster.predict(part, { training: true, outputMargin: true }),
          booster.predict(data, { training: true }),
        );
      }
      values.forEach((v, i) => out.numbers(`prediction ${i}`, v, floats(c.values[i] as string)));
    }
  } catch (e) {
    failed = (e as Error).message;
  }
  if (failed && !c.error) out.list.push(`failed: ${failed}`);
  if (!failed && c.error) out.list.push(`expected an error: ${c.error}`);
  return { differences: out.list, bothFailed: Boolean(failed && c.error) };
}
