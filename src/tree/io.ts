/** Conversion between trees and the document model of saved boosters. */
import { invalidModel } from '../errors.ts';
import { integer, member, numbers, optional, type Json, type JsonObject } from '../io/json.ts';
import { bitsToCategories, categoriesToBits, RegTree } from './regtree.ts';

/** Document of a tree. It shares the arrays of the tree, so it is written before the tree changes. */
export function saveTree(tree: RegTree, id: number): JsonObject {
  const n = tree.numNodes;
  const segments: number[] = [];
  const sizes: number[] = [];
  const nodes: number[] = [];
  const categories: number[] = [];
  for (let nid = 0; nid < n; ++nid) {
    if (!tree.isCat[nid]) continue;
    const cats = bitsToCategories(tree.catBits[nid]!);
    nodes.push(nid);
    segments.push(categories.length);
    sizes.push(cats.length);
    for (const c of cats) categories.push(c);
  }
  const wide = tree.numFeature > 0x7fffffff;
  const out: JsonObject = {
    id,
    tree_param: {
      num_deleted: String(tree.deleted.length),
      num_feature: String(tree.numFeature),
      num_nodes: String(n),
      size_leaf_vector: String(tree.numTargets),
    },
    split_type: tree.isCat.subarray(0, n),
    categories_segments: BigInt64Array.from(segments, BigInt),
    categories_sizes: BigInt64Array.from(sizes, BigInt),
    categories_nodes: Int32Array.from(nodes),
    categories: Int32Array.from(categories),
    loss_changes: tree.lossChg.subarray(0, n),
    sum_hessian: tree.sumHess.subarray(0, n),
    base_weights: tree.baseWeight.subarray(0, n * tree.numSplitTargets),
    left_children: tree.left.subarray(0, n),
    right_children: tree.right.subarray(0, n),
    parents: tree.parent.subarray(0, n),
    split_indices: wide
      ? BigInt64Array.from(tree.splitIndex.subarray(0, n), BigInt)
      : Int32Array.from(tree.splitIndex.subarray(0, n)),
    split_conditions: tree.splitCond.subarray(0, n),
    default_left: tree.defaultLeft.subarray(0, n),
  };
  if (tree.isVector) out['leaf_weights'] = tree.leafWeights;
  return out;
}

/** Reads a tree of a model with the given numbers of features and outputs. */
export function loadTree(json: Json, features: number, outputs: number): RegTree {
  const param = member(json, 'tree_param');
  const n = integer(member(param, 'num_nodes'), 'num_nodes');
  const numTargets = Math.max(1, integer(member(param, 'size_leaf_vector'), 'size_leaf_vector'));
  if (numTargets > 1 && numTargets !== outputs) throw invalidModel(`A tree has ${numTargets} outputs, the model has ${outputs}.`);
  const numFeature = integer(member(param, 'num_feature'), 'num_feature');
  if (numFeature > features) throw invalidModel(`A tree has ${numFeature} features, the model has ${features}.`);
  const numDeleted = integer(optional(param, 'num_deleted') ?? 0, 'num_deleted');
  const left = numbers(member(json, 'left_children'), 'left_children');
  if (n < 1 || left.length !== n) throw invalidModel(`Expected ${left.length} tree nodes, \`num_nodes\` is ${n}.`);
  const tree = new RegTree(numTargets, numFeature, n);
  tree.numNodes = n;
  const column = (key: string, length = n): ArrayLike<number> => {
    const v = numbers(member(json, key), key);
    if (v.length !== length) throw invalidModel(`\`${key}\` holds ${v.length} values, expected ${length}.`);
    return v;
  };
  tree.left.set(left);
  tree.right.set(column('right_children'));
  tree.parent.set(column('parents'));
  tree.splitIndex.set(column('split_indices'));
  tree.splitCond.set(column('split_conditions'));
  const toLeft = column('default_left');
  for (let nid = 0; nid < n; ++nid) tree.defaultLeft[nid] = toLeft[nid] ? 1 : 0;
  // Vector leaves of XGBoost 2 and 3.0 are stored among the node weights and come without statistics.
  const inlineLeaves = tree.isVector && optional(json, 'leaf_weights') === undefined;
  if (!inlineLeaves) {
    tree.lossChg.set(column('loss_changes'));
    tree.sumHess.set(column('sum_hessian'));
  }

  const weights = numbers(member(json, 'base_weights'), 'base_weights');
  tree.numSplitTargets = numTargets === 1 ? 1 : weights.length / n;
  if (weights.length === 0 || weights.length !== n * tree.numSplitTargets || !Number.isInteger(tree.numSplitTargets)) {
    throw invalidModel(`\`base_weights\` holds ${weights.length} values for ${n} nodes.`);
  }
  tree.baseWeight = Float32Array.from(weights);
  tree.catBits = new Array<Uint32Array | null>(n).fill(null);
  if (optional(json, 'split_type') !== undefined) loadCategories(json, tree, column('split_type'));
  if (inlineLeaves) {
    if (tree.numSplitTargets !== numTargets) throw invalidModel(`\`base_weights\` holds ${weights.length} values, expected ${n * numTargets}.`);
    const leaves = Array.from({ length: n }, (_, nid) => nid).filter((nid) => tree.isLeaf(nid));
    tree.leafWeights = new Float32Array(leaves.length * numTargets);
    leaves.forEach((nid, row) => {
      tree.right[nid] = row;
      tree.leafWeights.set(tree.baseWeight.subarray(nid * numTargets, (nid + 1) * numTargets), row * numTargets);
    });
  } else if (tree.isVector) {
    tree.leafWeights = Float32Array.from(numbers(member(json, 'leaf_weights'), 'leaf_weights'));
  } else {
    for (let nid = 1; nid < n; ++nid) if (tree.isDeleted(nid)) tree.deleted.push(nid);
    if (tree.deleted.length !== numDeleted) {
      throw invalidModel(`Found ${tree.deleted.length} deleted nodes, \`num_deleted\` is ${numDeleted}.`);
    }
  }
  checkStructure(tree);
  return tree;
}

function loadCategories(json: Json, tree: RegTree, splitType: ArrayLike<number>): void {
  const nodes = numbers(member(json, 'categories_nodes'), 'categories_nodes');
  const segments = numbers(member(json, 'categories_segments'), 'categories_segments');
  const sizes = numbers(member(json, 'categories_sizes'), 'categories_sizes');
  const cats = numbers(member(json, 'categories'), 'categories');
  tree.isCat.set(splitType);
  for (let i = 0; i < nodes.length; ++i) {
    const nid = nodes[i]!;
    const own = Array.prototype.slice.call(cats, segments[i]!, segments[i]! + sizes[i]!) as number[];
    if (!(nid >= 0 && nid < tree.numNodes) || own.length === 0 || own.some((c) => !(c >= 0 && c < 16777216))) {
      throw invalidModel(`Node ${nid} has an invalid set of categories.`);
    }
    tree.catBits[nid] = categoriesToBits(own);
  }
  for (let nid = 0; nid < tree.numNodes; ++nid) {
    if (tree.isCat[nid] && tree.catBits[nid] === null) throw invalidModel(`Node ${nid} lacks its categories.`);
  }
}

/** Makes sure that walking the tree from the root ends in a leaf. */
function checkStructure(tree: RegTree): void {
  const n = tree.numNodes;
  const seen = new Uint8Array(n);
  const rows = tree.isVector ? tree.leafWeights.length / tree.numTargets : 0;
  const stack = [0];
  while (stack.length > 0) {
    const nid = stack.pop()!;
    if (!(nid >= 0 && nid < n) || seen[nid]) throw invalidModel(`Tree node ${nid} is out of range or has two parents.`);
    seen[nid] = 1;
    if (tree.isLeaf(nid)) {
      if (tree.isVector && !(tree.right[nid]! >= 0 && tree.right[nid]! < rows)) {
        throw invalidModel(`Leaf ${nid} refers to a missing leaf vector.`);
      }
      continue;
    }
    if (tree.splitIndex[nid]! >= tree.numFeature) {
      throw invalidModel(`Tree node ${nid} splits on feature ${tree.splitIndex[nid]}, the model has ${tree.numFeature}.`);
    }
    stack.push(tree.right[nid]!, tree.left[nid]!);
  }
}
