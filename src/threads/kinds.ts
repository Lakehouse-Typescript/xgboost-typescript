import { ANSWERS, LEAVES } from '../booster/team.ts';
import { BINS, SKETCHES, SORTS } from '../data/team.ts';
import { LOSSES } from '../metric/team.ts';
import { GRADIENTS, TRANSFORMS } from '../objective/team.ts';
import { COLUMNS } from '../tree/exact-team.ts';
import { SAMPLES } from '../tree/sampler.ts';
import { TREES } from '../tree/units.ts';
import type { Kind } from './pool.ts';

/** Everything threads can do together. Each kind stands at the place its `id` tells. */
export const KINDS = [TREES, SKETCHES, BINS, GRADIENTS, ANSWERS, LEAVES, COLUMNS, SORTS, SAMPLES, LOSSES, TRANSFORMS] as unknown as readonly Kind<object, unknown>[];
