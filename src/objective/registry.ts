/** Lookup of learning objectives by name. */
import { invalidParam } from '../errors.ts';
import { Softmax } from './multiclass.ts';
import { NormalLikelihood } from './normal.ts';
import type { Objective } from './objective.ts';
import { AbsoluteError, ExpectileError, QuantileError } from './quantile.ts';
import { LambdaRank } from './ranking.ts';
import { Gamma, Hinge, Logistic, Poisson, PseudoHuber, SquaredError, SquaredLog, Tweedie } from './regression.ts';
import { AcceleratedFailureTime, Cox } from './survival.ts';

const FACTORIES = {
  'reg:squarederror': () => new SquaredError(),
  'reg:squaredlogerror': () => new SquaredLog('reg:squaredlogerror'),
  'reg:squaredlog1perror': () => new SquaredLog('reg:squaredlog1perror'),
  'reg:logistic': () => new Logistic('reg:logistic'),
  'reg:pseudohubererror': () => new PseudoHuber(),
  'reg:absoluteerror': () => new AbsoluteError(),
  'reg:quantileerror': () => new QuantileError(),
  'reg:expectileerror': () => new ExpectileError(),
  'reg:normal': () => new NormalLikelihood(),
  'reg:gamma': () => new Gamma(),
  'reg:tweedie': () => new Tweedie(),
  'count:poisson': () => new Poisson(),
  'binary:logistic': () => new Logistic('binary:logistic'),
  'binary:logitraw': () => new Logistic('binary:logitraw'),
  'binary:hinge': () => new Hinge(),
  'multi:softmax': () => new Softmax('multi:softmax'),
  'multi:softprob': () => new Softmax('multi:softprob'),
  'rank:ndcg': () => new LambdaRank('rank:ndcg'),
  'rank:map': () => new LambdaRank('rank:map'),
  'rank:pairwise': () => new LambdaRank('rank:pairwise'),
  'survival:aft': () => new AcceleratedFailureTime(),
  'survival:cox': () => new Cox(),
} satisfies Record<string, () => Objective>;

/** Name of a built-in objective. */
export type ObjectiveName = keyof typeof FACTORIES;

const OBJECTIVES = Object.keys(FACTORIES) as ObjectiveName[];

export function createObjective(name: string): Objective {
  if (name === 'reg:linear') name = 'reg:squarederror';
  if (!Object.hasOwn(FACTORIES, name)) {
    throw invalidParam(`Unknown objective "${name}". Available: ${OBJECTIVES.join(', ')}.`);
  }
  return FACTORIES[name as ObjectiveName]();
}
