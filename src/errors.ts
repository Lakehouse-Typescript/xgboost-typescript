/**
 * Stable machine-readable error codes carried by {@link XGBoostError}.
 *
 * - `ERR_INVALID_PARAMETER`: a training or booster parameter has a value outside its range.
 * - `ERR_INVALID_DATA`: a matrix, label, weight or other input has the wrong shape or content.
 * - `ERR_INVALID_MODEL`: a serialized model could not be read.
 * - `ERR_FEATURE_MISMATCH`: feature names, types or counts differ between model and data.
 * - `ERR_NOT_FITTED`: an estimator or booster was used before training.
 * - `ERR_UNSUPPORTED`: the combination of options has no meaning in XGBoost.
 */
export type XGBoostErrorCode =
  | 'ERR_INVALID_PARAMETER'
  | 'ERR_INVALID_DATA'
  | 'ERR_INVALID_MODEL'
  | 'ERR_FEATURE_MISMATCH'
  | 'ERR_NOT_FITTED'
  | 'ERR_UNSUPPORTED';

/** Error thrown by every part of the library. Branch on {@link XGBoostError.code}. */
export class XGBoostError extends Error {
  /** Stable machine-readable code. */
  readonly code: XGBoostErrorCode;
  override readonly name = 'XGBoostError';

  constructor(code: XGBoostErrorCode, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.code = code;
  }
}

export function invalidParam(message: string): XGBoostError {
  return new XGBoostError('ERR_INVALID_PARAMETER', message);
}
export function invalidData(message: string): XGBoostError {
  return new XGBoostError('ERR_INVALID_DATA', message);
}
export function invalidModel(message: string, cause?: unknown): XGBoostError {
  return new XGBoostError('ERR_INVALID_MODEL', message, cause === undefined ? undefined : { cause });
}
export function unsupported(message: string, cause?: unknown): XGBoostError {
  return new XGBoostError('ERR_UNSUPPORTED', message, cause === undefined ? undefined : { cause });
}

/** A value as messages show it. */
export function show(value: unknown): string {
  if (typeof value === 'number') return String(value);
  if (typeof value === 'bigint') return `${value}n`;
  if (typeof value === 'function' || typeof value === 'symbol') return `a ${typeof value}`;
  let text: string | undefined;
  try {
    text = JSON.stringify(ArrayBuffer.isView(value) ? Array.from(value as unknown as ArrayLike<number>) : value);
  } catch {
    text = Array.isArray(value) ? 'an array' : 'an object';
  }
  if (text === undefined) return 'undefined';
  return text.length > 200 ? `${text.slice(0, 200)}…` : text;
}
