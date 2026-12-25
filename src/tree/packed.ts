/** Trees in one piece of shared memory, which other threads get much faster than thousands of small arrays. */
import { sharedInt32 } from '../threads/memory.ts';
import { RegTree } from './regtree.ts';

/** What predictions need to know about trees. */
export interface PackedTrees {
  /** {@link HEAD} numbers per tree: width of a leaf, nodes, length of the leaf vectors, first word, words of categories. */
  readonly heads: Int32Array;
  readonly words: Int32Array;
}

const HEAD = 5;
/** Words per node: children, parent, feature, threshold, hessian. */
const COLUMNS = 6;
/** Words for one byte per node. */
const bytes = (nodes: number): number => Math.ceil(nodes / 4);

export function packTrees(trees: readonly RegTree[]): PackedTrees {
  const heads = sharedInt32(HEAD * trees.length);
  let size = 0;
  trees.forEach((t, i) => {
    // The bit sets of categories follow, each after its node and length.
    const sets = t.hasCategorical() ? t.catBits.reduce((n, bits) => n + (bits === null ? 0 : 2 + bits.length), 0) : 0;
    const vectors = t.isVector ? t.leafWeights.length : 0;
    heads.set([t.numTargets, t.numNodes, vectors, size, sets], HEAD * i);
    size += COLUMNS * t.numNodes + 2 * bytes(t.numNodes) + vectors + sets;
  });
  const words = sharedInt32(size);
  const floats = new Float32Array(words.buffer);
  const flags = new Uint8Array(words.buffer);
  trees.forEach((t, i) => {
    const n = t.numNodes;
    let at = heads[HEAD * i + 3]!;
    for (const column of [t.left, t.right, t.parent, t.splitIndex]) {
      words.set(column.subarray(0, n), at);
      at += n;
    }
    for (const column of [t.splitCond, t.sumHess]) {
      floats.set(column.subarray(0, n), at);
      at += n;
    }
    for (const column of [t.defaultLeft, t.isCat]) {
      flags.set(column.subarray(0, n), 4 * at);
      at += bytes(n);
    }
    if (t.isVector) floats.set(t.leafWeights, at);
    at += heads[HEAD * i + 2]!;
    if (heads[HEAD * i + 4] === 0) return;
    t.catBits.forEach((bits, nid) => {
      if (bits === null) return;
      words.set([nid, bits.length], at);
      words.set(bits, at + 2);
      at += 2 + bits.length;
    });
  });
  return { heads, words };
}

export function unpackTrees({ heads, words }: PackedTrees, numFeature: number): RegTree[] {
  const { buffer } = words;
  return Array.from({ length: heads.length / HEAD }, (_, i) => {
    const [numTargets, n, vectors, first, sets] = heads.subarray(HEAD * i, HEAD * (i + 1)) as unknown as [number, number, number, number, number];
    let at = 4 * first;
    /** Position of the next `size` words. */
    const next = (size: number): number => (at += 4 * size) - 4 * size;
    const tree = Object.assign(Object.create(RegTree.prototype) as RegTree, {
      numTargets, numFeature,
      numNodes: n,
      left: new Int32Array(buffer, next(n), n),
      right: new Int32Array(buffer, next(n), n),
      parent: new Int32Array(buffer, next(n), n),
      splitIndex: new Uint32Array(buffer, next(n), n),
      splitCond: new Float32Array(buffer, next(n), n),
      sumHess: new Float32Array(buffer, next(n), n),
      defaultLeft: new Uint8Array(buffer, next(bytes(n)), n),
      isCat: new Uint8Array(buffer, next(bytes(n)), n),
      leafWeights: new Float32Array(buffer, next(vectors), vectors),
      catBits: [] as (Uint32Array | null)[],
    });
    const end = at + 4 * sets;
    if (sets > 0) tree.catBits = Array.from({ length: n }, () => null);
    while (at < end) {
      const [nid, size] = words.subarray(at / 4, at / 4 + 2) as unknown as [number, number];
      next(2);
      tree.catBits[nid] = new Uint32Array(buffer, next(size), size);
    }
    return tree;
  });
}
