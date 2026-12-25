/** Human readable forms of a tree: text, JSON and Graphviz. */
import { invalidData } from '../errors.ts';
import { formatG } from '../math/format.ts';
import { bitsToCategories, type RegTree } from './regtree.ts';

/** `i` indicator, `q` quantitative, `int` integer, `float` real, `c` categorical. */
export type FeatureType = 'i' | 'q' | 'int' | 'float' | 'c';

/** Display names and types of the features. Each list is empty or covers every feature. */
export interface FeatureMap {
  readonly names: readonly string[];
  readonly types: readonly FeatureType[];
}

/** Styling of Graphviz output. */
export interface GraphvizStyle {
  /** Edge color of the branch that missing values take. */
  readonly yesColor?: string | undefined;
  /** Edge color of the other branch. */
  readonly noColor?: string | undefined;
  /** Layout direction, `TB` or `LR`. */
  readonly rankdir?: string | undefined;
  /** Attributes of split nodes, for example `{ shape: 'box' }`. */
  readonly conditionNode?: Readonly<Record<string, string>> | undefined;
  /** Attributes of leaf nodes. */
  readonly leafNode?: Readonly<Record<string, string>> | undefined;
  /** Attributes of the whole graph. */
  readonly graph?: Readonly<Record<string, string>> | undefined;
}

function show(v: number): string {
  return formatG(v, 9);
}

function escape(name: string): string {
  let out = '';
  for (let i = 0; i < name.length; ++i) {
    const ch = name[i]!;
    const code = name.charCodeAt(i);
    if (ch === '\\') out += name[i + 1] === 'u' ? '\\' : '\\\\';
    else if (ch === '"') out += '\\"';
    else if (ch === '\b') out += '\\b';
    else if (ch === '\f') out += '\\f';
    else if (ch === '\n') out += '\\n';
    else if (ch === '\r') out += '\\r';
    else if (ch === '\t') out += '\\t';
    else if (code <= 0x1f) out += `\\u${code.toString(16).padStart(4, '0')}`;
    else out += ch;
  }
  return out;
}

class View {
  readonly tree: RegTree;
  readonly fmap: FeatureMap;

  constructor(tree: RegTree, fmap: FeatureMap) {
    this.tree = tree;
    this.fmap = fmap;
  }

  name(nid: number): string {
    const f = this.tree.splitIndex[nid]!;
    return escape(this.fmap.names[f] ?? `f${f}`);
  }

  /** Type declared by the feature map after checking it against the split. */
  kind(nid: number): FeatureType | null {
    const f = this.tree.splitIndex[nid]!;
    const type = this.fmap.types[f];
    if (type === undefined) return this.tree.isCat[nid] ? 'c' : null;
    if ((type === 'c') !== (this.tree.isCat[nid] === 1)) {
      const actual = this.tree.isCat[nid] ? 'categorical' : 'numerical';
      throw invalidData(`Feature "${this.fmap.names[f] ?? `f${f}`}" is of type \`${type}\` while the tree splits it as ${actual}.`);
    }
    return type;
  }

  categories(nid: number): number[] {
    return bitsToCategories(this.tree.catBits[nid]!);
  }

  leaf(nid: number, truncate: boolean): string {
    const { tree } = this;
    if (!tree.isVector) return show(tree.leafValue(nid));
    const k = tree.numTargets;
    const at = tree.right[nid]! * k;
    const v = Array.from(tree.leafWeights.subarray(at, at + k), show);
    return `[${truncate && k > 3 ? `${v[0]}, ${v[1]}, ..., ${v[k - 1]}` : v.join(', ')}]`;
  }

  /** Threshold of a split. Integer features show the smallest integer that goes right. */
  threshold(nid: number, json: boolean): string {
    const c = this.tree.splitCond[nid]!;
    if (this.kind(nid) === 'int' && Number.isFinite(c) && c >= -(2 ** 63) && c < 2 ** 63) {
      return String(BigInt(Math.ceil(c)));
    }
    if (json && !Number.isFinite(c)) return c !== c ? 'NaN' : c > 0 ? 'Infinity' : '-Infinity';
    return show(c);
  }
}

/** A node to visit, or finished text. */
type Part = string | { readonly nid: number; readonly depth: number };

/** Joins the text of all nodes, starting at the root. Trees can be too deep for recursion. */
function join(visit: (nid: number, depth: number) => readonly Part[]): string {
  const out: string[] = [];
  const open: Part[] = [{ nid: 0, depth: 0 }];
  while (open.length > 0) {
    const part = open.pop()!;
    if (typeof part === 'string') out.push(part);
    else open.push(...visit(part.nid, part.depth).toReversed());
  }
  return out.join('');
}

export function dumpText(tree: RegTree, fmap: FeatureMap, withStats: boolean): string {
  const view = new View(tree, fmap);
  return join((nid, depth) => {
    const tabs = '\t'.repeat(depth);
    if (tree.isLeaf(nid)) {
      const stats = withStats ? `,cover=${show(tree.sumHess[nid]!)}` : '';
      return [`${tabs}${nid}:leaf=${view.leaf(nid, true)}${stats}\n`];
    }
    const l = tree.left[nid]!;
    const r = tree.right[nid]!;
    const missing = tree.defaultChild(nid);
    const kind = view.kind(nid);
    let line: string;
    if (kind === 'i') {
      line = `${nid}:[${view.name(nid)}] yes=${tree.defaultLeft[nid] ? r : l},no=${missing}`;
    } else if (kind === 'c') {
      line = `${tabs}${nid}:[${view.name(nid)}:{${view.categories(nid).join(',')}}] yes=${r},no=${l},missing=${missing}`;
    } else {
      line = `${tabs}${nid}:[${view.name(nid)}<${view.threshold(nid, false)}] yes=${l},no=${r},missing=${missing}`;
    }
    if (withStats) line += `,gain=${show(tree.lossChg[nid]!)},cover=${show(tree.sumHess[nid]!)}`;
    return [`${line}\n`, { nid: l, depth: depth + 1 }, { nid: r, depth: depth + 1 }];
  });
}

export function dumpJson(tree: RegTree, fmap: FeatureMap, withStats: boolean): string {
  const view = new View(tree, fmap);
  return join((nid, depth) => {
    const indent = '  '.repeat(depth + 1);
    const start = `${depth === 0 ? '' : '\n'}${indent}`;
    if (tree.isLeaf(nid)) {
      const stat = withStats ? `, "cover": ${show(tree.sumHess[nid]!)} ` : '';
      return [`${start}{ "nodeid": ${nid}, "leaf": ${view.leaf(nid, false)} ${stat}}`];
    }
    const l = tree.left[nid]!;
    const r = tree.right[nid]!;
    const missing = tree.defaultChild(nid);
    const kind = view.kind(nid);
    let node = ` "nodeid": ${nid}, "depth": ${depth}, "split": "${view.name(nid)}", `;
    if (kind === 'i') {
      node += `"yes": ${tree.defaultLeft[nid] ? r : l}, "no": ${missing}`;
    } else if (kind === 'c') {
      node += `"split_condition": [${view.categories(nid).join(', ')}], "yes": ${r}, "no": ${l}, "missing": ${missing}`;
    } else {
      node += `"split_condition": ${view.threshold(nid, true)}, "yes": ${l}, "no": ${r}, "missing": ${missing}`;
    }
    const stat = withStats ? `, "gain": ${show(tree.lossChg[nid]!)}, "cover": ${show(tree.sumHess[nid]!)}` : '';
    return [
      `${start}{${node} ${stat}, "children": [`,
      { nid: l, depth: depth + 1 },
      ', ',
      { nid: r, depth: depth + 1 },
      `\n${indent}]}`,
    ];
  });
}

function attributes(style: Readonly<Record<string, string>> | undefined): string {
  return Object.entries(style ?? {})
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([k, v]) => `${k}="${v}" `)
    .join('');
}

export function dumpDot(tree: RegTree, fmap: FeatureMap, withStats: boolean, style: GraphvizStyle = {}): string {
  const view = new View(tree, fmap);
  const { yesColor = '#0000FF', noColor = '#FF0000', rankdir = 'TB' } = style;
  const condition = attributes(style.conditionNode);
  const leaf = attributes(style.leafNode);
  const graph = Object.entries(style.graph ?? {})
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([k, v]) => `    graph [ ${k}="${v}" ]\n`)
    .join('');
  const nodes = join((nid, depth) => {
    if (tree.isLeaf(nid)) {
      const cover = withStats ? `\ncover=${show(tree.sumHess[nid]!)}` : '';
      return [`    ${nid} [ label="leaf=${view.leaf(nid, true)}${cover}" ${leaf}]\n`];
    }
    const l = tree.left[nid]!;
    const r = tree.right[nid]!;
    const missing = tree.defaultChild(nid);
    const cat = tree.isCat[nid] === 1;
    const f = tree.splitIndex[nid]!;
    const indicator = fmap.types[f] === 'i';
    const label = cat ? `:{${view.categories(nid).join(',')}}` : indicator ? '' : `<${show(tree.splitCond[nid]!)}`;
    const stat = withStats ? `\ngain=${show(tree.lossChg[nid]!)}\ncover=${show(tree.sumHess[nid]!)}` : '';
    const edge = (child: number, yes: boolean): string =>
      `    ${nid} -> ${child} [label="${yes ? 'yes' : 'no'}${missing === child ? ', missing' : ''}" ` +
      `color="${missing === child ? yesColor : noColor}"]\n`;
    return [
      `    ${nid} [ label="${view.name(nid)}${label}${stat}" ${condition}]\n${edge(l, !cat)}${edge(r, cat)}\n`,
      { nid: l, depth: depth + 1 },
      '\n',
      { nid: r, depth: depth + 1 },
    ];
  });
  return `digraph {\n    graph [ rankdir=${rankdir} ]\n${graph}\n${nodes}}`;
}
