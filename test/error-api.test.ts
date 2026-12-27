import assert from 'node:assert/strict';
import { test } from 'node:test';
import { XGBoostError, isXGBoostError } from '../src/error-catalog.ts';
import { isXGBoostError as fromRoot } from '../src/index.ts';

test('XGBoostError matches by class and code', () => {
  assert.equal(fromRoot, isXGBoostError);
  const error: unknown = new XGBoostError('ERR_INVALID_DATA', 'Expected a matrix');
  assert.equal(isXGBoostError(error, 'ERR_NOT_FITTED'), false);
  assert.equal(isXGBoostError(error, 'ERR_NOT_FITTED', 'ERR_INVALID_DATA'), true);
  assert.ok(isXGBoostError(error, 'ERR_INVALID_DATA'));
  const actual: 'ERR_INVALID_DATA' = error.code;
  assert.equal(actual, 'ERR_INVALID_DATA');
  assert.ok(isXGBoostError(error));
  assert.equal(isXGBoostError({ code: 'ERR_INVALID_DATA' }), false);
  assert.equal(isXGBoostError(null), false);
});
