/** Parameters with the names they have in Python. */
import { toCamel } from '../config/spec.ts';
import type { ObjectiveName } from '../objective/registry.ts';
import { ESTIMATOR_ONLY, type EstimatorParams } from './estimators.ts';
import { checkObject, PARAMETER_NAMES, toSnake, type Params } from './params.ts';

type CamelToSnake<S extends string> = S extends `${infer A}${infer B}`
  ? `${A extends Lowercase<A> ? A : `_${Lowercase<A>}`}${CamelToSnake<B>}`
  : S;

type SnakeCase<P> = {
  [K in keyof P as K extends string ? CamelToSnake<K> : never]: P[K] | (K extends 'monotoneConstraints' | 'interactionConstraints' ? string : never);
};

/** {@link Params} with the names XGBoost uses in Python: `max_depth`, `learning_rate` and so on. */
export type SnakeCaseParams = SnakeCase<Params>;
/** Parameters of the estimators with the names they have in Python, `n_estimators` for example. */
export type SnakeCaseEstimatorParams = SnakeCase<EstimatorParams>;

/**
 * Converts a parameter set written for XGBoost's Python package.
 *
 * @example
 * ```ts
 * const params = fromPythonParams({ max_depth: 4, eta: 0.1, objective: 'binary:logistic' });
 * const model = new XGBClassifier(fromPythonParams({ n_estimators: 200, max_depth: 4 }));
 * ```
 */
export function fromPythonParams<O extends ObjectiveName | undefined = undefined>(
  params: SnakeCaseEstimatorParams & { objective?: O },
): EstimatorParams & { objective?: O } {
  const given = checkObject(params, [...PARAMETER_NAMES, ...ESTIMATOR_ONLY].map(toSnake));
  return Object.fromEntries(Object.entries(given).map(([k, v]) => [toCamel(k), v]));
}
