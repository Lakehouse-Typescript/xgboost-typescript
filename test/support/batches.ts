/** Replays the runs of `reference/batches.py` on data that comes in batches. */
import { datasetOf } from '../../src/api/dmatrix.ts';
import { QuantileDMatrix, type BatchesOptions, type DataBatch, type DMatrix, type LabelInput } from '../../src/index.ts';
import { compareCore, matrix, type Outcome } from './core.ts';
import { floats } from './text.ts';

/** The batches of a recorded data set. */
function* batchesOf(d: any): Generator<DataBatch> {
  const { data, cols, targets, group, batches, batchGroups } = { ...d, data: matrix(d) };
  const [y, weight, lower, upper, margin] = [d.y, d.weight, d.lower, d.upper, d.margin].map((v) => floats(v));
  for (let i = 0; i + 1 < batches.length; ++i) {
    const [b, e] = [batches[i], batches[i + 1]];
    const shape = [e - b, cols] as const;
    const rows = (v: Float32Array | null | undefined, width: number): LabelInput | undefined =>
      v ? { data: v.subarray(b * width, e * width), shape: [e - b, width] } : undefined;
    const out: DataBatch = { data: { data: data.values.subarray(b * cols, e * cols), shape } };
    if (data.kind === 'csr') {
      const [from, to] = [data.indptr[b], data.indptr[e]];
      const indptr = data.indptr.slice(b, e + 1).map((p: number) => p - from);
      out.data = { format: 'csr', indptr, indices: data.indices.subarray(from, to), data: data.values.subarray(from, to), shape };
    }
    out.label = rows(y, targets);
    out.baseMargin = rows(margin, margin ? margin.length / d.rows : 1);
    out.labelLowerBound = lower?.subarray(b, e);
    out.labelUpperBound = upper?.subarray(b, e);
    if (group) out.group = group.slice(batchGroups[i], batchGroups[i + 1]);
    const byGroup = group && weight?.length === group.length;
    out.weight = byGroup ? weight!.subarray(batchGroups[i], batchGroups[i + 1]) : weight?.subarray(b, e);
    yield out;
  }
}

export async function compareBatches(c: any): Promise<Outcome> {
  const maxBin = Number(Object.fromEntries(c.params).max_bin ?? 256);
  const read = async (d: any, options: () => BatchesOptions): Promise<() => DMatrix> => {
    try {
      const out = await QuantileDMatrix.fromBatches(() => batchesOf(d), options());
      return () => out;
    } catch (e) {
      return () => {
        throw e;
      };
    }
  };
  const own = { maxBin, featureNames: c.names, featureTypes: c.types };
  const train = await read(c.train, () => ({ ...own, featureWeights: floats(c.featureWeights) }));
  if (c.validation === 'plain') return compareCore(c, { train: () => datasetOf(train()) });
  const test = await read(c.test, () => (c.validation === 'own' ? own : { ref: train() }));
  return compareCore(c, { train: () => datasetOf(train()), test: () => datasetOf(test()) });
}
