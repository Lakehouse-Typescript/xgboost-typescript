import { XGBoostError } from './errors.ts';

export { XGBoostError, type XGBoostErrorCode } from './errors.ts';

/** Match XGBoostError and optionally narrow its code. */
export function isXGBoostError<Code extends XGBoostError['code']>(
  error: unknown, code: Code, ...others: Code[]
): error is XGBoostError & { readonly code: Code };
export function isXGBoostError(
  error: unknown, ...codes: XGBoostError['code'][]
): error is XGBoostError;
export function isXGBoostError(
  error: unknown, ...codes: XGBoostError['code'][]
): error is XGBoostError {
  return error instanceof XGBoostError &&
    (codes.length === 0 || codes.includes(error.code));
}
