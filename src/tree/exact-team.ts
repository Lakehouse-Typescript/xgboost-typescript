/** Searching sorted columns for splits on several threads. */
import type { Dataset } from '../data/dataset.ts';
import type { ColumnMatrix } from '../data/matrix.ts';
import { sharedFloat32, sharedFloat64, sharedInt32, sharedUint32, sharedUint8, toShared } from '../threads/memory.ts';
import { parallel, threads, type Kind } from '../threads/pool.ts';
import type { InteractionConstraints } from './constraints.ts';
import type { TreeParams } from './params.ts';
import { ColumnScanner, SPLIT } from './scanner.ts';

/** Most splits that wait for a comparison, by unit and node. */
const MOST = 1 << 20;
const FIRST_ROOM = 64;
/** Sums and gain of a node. */
const NODE = 3;

interface Raw {
  readonly param: TreeParams;
  readonly nCol: number;
  readonly columns: ColumnMatrix;
  readonly gradient: Float32Array;
  readonly position: Int32Array;
  /** Most nodes of a level. */
  readonly room: number;
  /** First node of the level, number of nodes, features and units. */
  readonly level: Int32Array;
  readonly features: Uint32Array;
  readonly ways: Uint8Array;
  readonly nodes: Float64Array;
  readonly bounds: Float32Array;
  /** By node, marks of the features it can use. */
  readonly marks: Uint8Array;
  /** Best split by unit and node. */
  readonly splits: Float64Array;
}

export const COLUMNS: Kind<Raw, Raw & { scanner: ColumnScanner }> = {
  id: 6,
  attach: (raw) => ({ ...raw, scanner: new ColumnScanner(raw.param, raw.nCol, raw.gradient, raw.position) }),
  run(o, _op, unit) {
    const { nCol, nodes, marks, features, ways, room, scanner } = o;
    const [first, count, n, units] = o.level as unknown as [number, number, number, number];
    const table = scanner.nodes;
    const level = Array.from({ length: count }, (_, i) => first + i);
    table.resize(first + count);
    level.forEach((nid, i) => {
      table.sumG[nid] = nodes[NODE * i]!;
      table.sumH[nid] = nodes[NODE * i + 1]!;
      table.gain[nid] = nodes[NODE * i + 2]!;
      scanner.bounds.load(nid, o.bounds, 2 * i);
    });
    // The best splits of earlier units stay. A thread takes its units in ascending order, so among equal splits the
    // first one still wins.
    for (let j = Math.floor((unit * n) / units), e = Math.floor(((unit + 1) * n) / units); j < e; ++j) {
      const f = features[j]!;
      scanner.scan(o.columns, f, level, level.filter((_, i) => marks[i * nCol + f] === 1), ways[j]!);
    }
    level.forEach((nid, i) => table.save(nid, o.splits, SPLIT * (unit * room + i)));
  },
};

/** Looks for the splits of one tree together with other threads. */
export class ColumnTeam {
  readonly position: Int32Array;
  private readonly size: number;
  private raw: Raw | null = null;
  private readonly base: Pick<Raw, 'param' | 'nCol' | 'columns' | 'gradient' | 'position'>;

  private constructor(size: number, param: TreeParams, data: Dataset, gradient: Float32Array) {
    const { nRow, nCol } = data;
    this.size = size;
    this.position = sharedInt32(nRow).fill(0);
    this.base = { param, nCol, columns: data.columnsForThreads(), gradient: toShared(gradient), position: this.position };
  }

  /** Returns null when one thread does the work. */
  static create(param: TreeParams, data: Dataset, gradient: Float32Array): ColumnTeam | null {
    const size = threads(data.columns().row.length);
    return size === 1 || data.nCol < 2 ? null : new ColumnTeam(size, param, data, gradient);
  }

  private prepare(nodes: number): Raw {
    if (this.raw !== null && this.raw.room >= nodes) return this.raw;
    const { nCol } = this.base;
    let room = FIRST_ROOM;
    while (room < nodes) room *= 2;
    const units = Math.min(nCol, 8 * this.size, Math.floor(MOST / room));
    return (this.raw = {
      ...this.base, room,
      level: sharedInt32(4),
      features: sharedUint32(nCol),
      ways: sharedUint8(nCol),
      nodes: sharedFloat64(NODE * room),
      bounds: sharedFloat32(2 * room),
      marks: sharedUint8(room * nCol),
      splits: sharedFloat64(SPLIT * units * room),
    });
  }

  /** Finds the best split of every node of a level. Returns false when that needs too much room. */
  search(scanner: ColumnScanner, level: readonly number[], features: Uint32Array, ways: Uint8Array, interactions: InteractionConstraints): boolean {
    const { nCol } = this.base;
    if (2 * level.length > MOST || level.length * nCol > 16 * MOST) return false;
    const raw = this.prepare(level.length);
    const units = Math.min(features.length, raw.splits.length / (SPLIT * raw.room));
    if (units < 2) return false;
    const { nodes: table, bounds } = scanner;
    raw.level.set([level[0]!, level.length, features.length, units]);
    raw.features.set(features);
    raw.ways.set(ways);
    level.forEach((nid, i) => {
      raw.nodes.set([table.sumG[nid]!, table.sumH[nid]!, table.gain[nid]!], NODE * i);
      bounds.save(nid, raw.bounds, 2 * i);
      for (const f of features) raw.marks[i * nCol + f] = interactions.allows(nid, f) ? 1 : 0;
    });
    parallel(COLUMNS, raw, 0, units, this.size);
    for (let unit = 0; unit < units; ++unit) level.forEach((nid, i) => table.offer(nid, raw.splits, SPLIT * (unit * raw.room + i)));
    return true;
  }
}
