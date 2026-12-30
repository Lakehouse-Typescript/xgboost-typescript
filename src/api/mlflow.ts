import { invalidModel, invalidParam, unsupported } from '../errors.ts';
import { XGBOOST_VERSION } from '../learner/learner.ts';
import { Booster, type ModelInput } from './booster.ts';
import { XGBClassifier, XGBRanker, XGBRegressor, type ClassLabel } from './estimators.ts';

const boosterClass = 'xgboost.core.Booster';
const classifierClass = 'xgboost.sklearn.XGBClassifier';
const rankerClass = 'xgboost.sklearn.XGBRanker';
const regressorClass = 'xgboost.sklearn.XGBRegressor';

/** Build the MLmodel manifest and portable model file for MLflow's xgboost and python_function flavors. */
export function exportMlflowModel<L extends ClassLabel = number>(
  model: Booster | XGBClassifier<L> | XGBRanker | XGBRegressor,
  format: 'ubj' | 'json' = 'ubj',
): Record<string, string | Uint8Array> {
  if (format !== 'ubj' && format !== 'json') throw invalidParam('Choose "ubj" or "json" for the MLflow model.');
  let modelClass: string;
  if (model instanceof Booster) modelClass = boosterClass;
  else if (model instanceof XGBClassifier) {
    // Python's sklearn wrapper reconstructs labels from the number of classes.
    if (model.classes.some((label, i) => label !== i)) {
      throw unsupported('MLflow XGBClassifier needs class labels 0, 1, … in order. Export model.booster for raw predictions.');
    }
    modelClass = classifierClass;
  } else if (model instanceof XGBRanker) modelClass = rankerClass;
  else if (model instanceof XGBRegressor) modelClass = regressorClass;
  else throw invalidParam('Expected a Booster, XGBClassifier, XGBRanker or XGBRegressor.');

  const data = `model.${format}`;
  const booster = model instanceof Booster ? model : model.booster;
  const names = booster.featureNames;
  // A string signature would coerce a pandas categorical column to plain text.
  const signature = names && !booster.featureTypes?.includes('c')
    ? { inputs: JSON.stringify(names.map((name) => ({ type: 'double', name, required: true }))) }
    : undefined;
  const metadata = {
    flavors: {
      python_function: { loader_module: 'mlflow.xgboost', data },
      xgboost: { data, model_class: modelClass, model_format: format, xgb_version: XGBOOST_VERSION },
    },
    signature,
  };
  return { MLmodel: JSON.stringify(metadata, null, 2) + '\n', [data]: model.save(format) };
}

/**
 * Load an MLflow xgboost flavor using its model_class and the optional ordered input signature.
 * A classifier returns class IDs, while a Booster returns the objective's predictions.
 */
export function loadMlflowXGBoost(
  data: ModelInput,
  modelClass: string = boosterClass,
  inputNames?: readonly string[],
): Booster | XGBClassifier | XGBRanker | XGBRegressor {
  let model: Booster | XGBClassifier | XGBRanker | XGBRegressor;
  switch (modelClass) {
    case boosterClass: model = Booster.load(data); break;
    case classifierClass: model = XGBClassifier.load(data); break;
    case rankerClass: model = XGBRanker.load(data); break;
    case regressorClass: model = XGBRegressor.load(data); break;
    default: throw invalidModel(`Unsupported MLflow XGBoost model class: ${modelClass}.`);
  }
  if (inputNames !== undefined) {
    const booster = model instanceof Booster ? model : model.booster;
    const names = booster.featureNames;
    if (names === null) booster.featureNames = inputNames;
    else if (names.length !== inputNames.length || names.some((name, i) => name !== inputNames[i])) {
      throw invalidModel('MLflow signature names and order must match the XGBoost model.');
    }
  }
  return model;
}
