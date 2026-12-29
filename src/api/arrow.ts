/** Projection and logical values of Arrow tables and record batches. */
import { invalidData } from '../errors.ts';

/** Arrow table or record batch with position-based access to its columns. */
export interface ArrowTableInput {
  /** Number of rows. */
  readonly numRows: number;
  /** Names and logical types of the columns. */
  readonly schema: { readonly fields: readonly { readonly name: string; readonly type?: unknown }[] };
  /** Column at a position. */
  getChildAt(index: number): { readonly length?: number; get(row: number): unknown } | null;
}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null;
}

// arrow-typescript uses primitive names and tagged objects. Apache Arrow JS tags its data types.
function typeName(type: unknown): string | undefined {
  const name = isObject(type) ? type['kind'] ?? Reflect.get(type, Symbol.toStringTag) : type;
  return typeof name === 'string' ? name : undefined;
}

/** Encoded vectors expose decoded values. Follow the logical value type for their scale and type hints. */
function logicalType(type: unknown): unknown {
  let seen: Set<object> | undefined;
  while (isObject(type)) {
    const kind = typeName(type);
    const dictionary = kind === 'Dictionary' || kind === 'dictionary';
    if (!dictionary && kind !== 'RunEndEncoded' && kind !== 'runEndEncoded') break;
    seen ??= new Set();
    if (seen.has(type)) throw invalidData('Cyclic Arrow field type.');
    seen.add(type);
    const fields = type['fields'];
    const values = kind === 'runEndEncoded' && Array.isArray(fields) ? fields[1] : type['values'];
    type = dictionary ? (type['value'] ?? type['dictionary']) : isObject(values) ? values['type'] : undefined;
  }
  return type;
}

/** A projected vector. Its own accessor handles validity, offsets, chunks and dictionaries. */
export class ArrowColumn {
  readonly length: number;
  readonly type: unknown;
  readonly get: (row: number) => unknown;

  constructor(table: ArrowTableInput, index: number) {
    const { name, type } = table.schema.fields[index]!;
    const logical = logicalType(type);
    const kind = typeName(logical);
    if (kind !== undefined && /^(?:(?:date|time)(?:32|64)?|timestamp|duration|interval)$/i.test(kind)) {
      throw invalidData(
        `Arrow column "${name}" has temporal type ${kind}. Convert it to numbers in a consistent unit, such as days since a fixed date, for training and prediction.`,
      );
    }
    const child = table.getChildAt(index);
    if (typeof child?.get !== 'function') throw invalidData(`The Arrow table has no values for the column "${name}".`);
    if (child.length !== undefined && child.length !== table.numRows) {
      throw invalidData(`Arrow column "${name}" has ${child.length} values, expected ${table.numRows}.`);
    }
    this.length = table.numRows;
    this.type = logical;
    if (isObject(logical) && typeof logical['kind'] === 'string' && /^(?:decimal|Decimal(?:32|64|128|256))$/.test(logical['kind'])) {
      const scale = logical['scale'];
      if (typeof scale !== 'number' || !Number.isSafeInteger(scale)) throw invalidData('Expected an integer Arrow decimal scale.');
      this.get = (row) => {
        const value = child.get(row);
        if (value === null || value === undefined) return value;
        if (typeof value !== 'bigint' && !Number.isSafeInteger(value)) throw invalidData(`Expected an integer decimal coefficient in "${name}".`);
        return Number(`${value}e${-scale}`);
      };
    } else {
      this.get = (row) => {
        const value = child.get(row);
        if (typeof value !== 'bigint') return value;
        const number = Number(value);
        if (!Number.isSafeInteger(number)) {
          throw invalidData(`Arrow column "${name}" contains ${value} at row ${row}, outside the safe integer range. Use text for large identifiers.`);
        }
        return number;
      };
    }
  }
}

export function arrowColumns(table: ArrowTableInput) {
  const fields = table?.schema?.fields;
  if (!Array.isArray(fields) || typeof table.getChildAt !== 'function' || !Number.isSafeInteger(table.numRows) || table.numRows < 0 || table.numRows > 0xffffffff) {
    throw invalidData('An Arrow table has `numRows`, `schema.fields` and the method `getChildAt`.');
  }
  const names = Array.from(table.schema.fields, (f, i) => {
    if (typeof f?.name !== 'string') throw invalidData(`Field ${i} of the Arrow table has no name.`);
    return f.name;
  });
  const position = new Map(names.map((n, i) => [n, i]));
  if (position.size !== names.length) throw invalidData('Arrow field names must be unique.');
  return {
    nRow: table.numRows,
    names,
    column: (name: string) => new ArrowColumn(table, position.get(name)!),
  };
}

/** Labels and weights are numeric and complete. A feature's missing marker does not apply to them. */
export function arrowInfo(column: ArrowColumn, name: string): Float32Array {
  const values = new Float32Array(column.length);
  for (let i = 0; i < values.length; ++i) {
    const v = column.get(i);
    if (typeof v !== 'number' && typeof v !== 'boolean') throw invalidData(`Expected a number in Arrow column "${name}" at row ${i}.`);
    values[i] = Number(v);
  }
  return values;
}
