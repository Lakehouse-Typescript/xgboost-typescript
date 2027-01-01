/**
 * XGBoost for TypeScript.
 *
 * - {@link DMatrix}, {@link train}, {@link cv} and {@link Booster} follow XGBoost's own interface.
 * - {@link XGBRegressor}, {@link XGBClassifier} and {@link XGBRanker} offer `fit` and `predict`.
 *
 * @packageDocumentation
 */
export {
  Booster,
  type ContributionOptions,
  type CustomMetric,
  type CustomObjective,
  type DumpOptions,
  type GradientPair,
  type IterationRange,
  type LinearCoefficients,
  type ModelInput,
  type ModelJson,
  type PredictOptions,
  type PredictValueOptions,
  type TreeRow,
} from './api/booster.ts';
export {
  checkpoint,
  earlyStopping,
  learningRateSchedule,
  logEvaluation,
  type Callback,
  type EarlyStoppingOptions,
  type EvalHistory,
  type LogEvaluationOptions,
  type TrainingContext,
} from './api/callbacks.ts';
export { DMatrix, type ArrowDMatrixOptions, type DMatrixOptions, type UnknownCategories } from './api/dmatrix.ts';
export type { LabelInput, MetaInfo, ShapedLabels } from './api/info.ts';
export {
  XGBClassifier,
  XGBModel,
  XGBRanker,
  XGBRegressor,
  type ClassifierLoadParams,
  type ClassifierParams,
  type ClassifierPredictOptions,
  type ClassLabel,
  type EstimatorContributionOptions,
  type EstimatorParams,
  type EstimatorPredictOptions,
  type EvalSet,
  type FitOptions,
  type QueryInfo,
  type RankerParams,
  type RankFitOptions,
  type RegressionLabels,
} from './api/estimators.ts';
export type { Fold } from './api/folds.ts';
export type {
  ArrowTableInput,
  CellValue,
  ColumnsInput,
  DenseInput,
  MatrixInput,
  RecordInput,
  RecordsInput,
  RowsInput,
  SparseInput,
} from './api/input.ts';
export { exportMlflowModel, loadMlflowXGBoost } from './api/mlflow.ts';
export type { MonotoneDirection, Params } from './api/params.ts';
export { fromPythonParams, type SnakeCaseEstimatorParams, type SnakeCaseParams } from './api/python.ts';
export { Prediction, type NestedNumbers } from './api/prediction.ts';
export type { BatchSource, DataBatch, DataBatches } from './api/batches.ts';
export { QuantileDMatrix, type BatchesOptions, type QuantileDMatrixOptions } from './api/quantile.ts';
export {
  cv,
  cvAsync,
  train,
  trainAsync,
  type AsyncOptions,
  type CvOptions,
  type CvResult,
  type CvScores,
  type StopSignal,
  type TrainOptions,
  type TrainResult,
} from './api/training.ts';
export type { DumpFormat, ImportanceType } from './booster/booster.ts';
export { XGBoostError, type XGBoostErrorCode } from './errors.ts';
export type { Bytes } from './io/json.ts';
export { XGBOOST_VERSION } from './learner/learner.ts';
export type { MetricName, MetricBaseName } from './metric/registry.ts';
export type { ObjectiveName } from './objective/registry.ts';
export type { FeatureType, GraphvizStyle } from './tree/dump.ts';
export { setWarningHandler, type WarningHandler } from './warnings.ts';
export { isXGBoostError } from './error-catalog.ts';
