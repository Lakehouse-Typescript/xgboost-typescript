# XGBoost TypeScript — Gradient-boosted trees in JavaScript

Train and explain gradient-boosted trees in TypeScript and run XGBoost models in Node.js and browsers. Train in Python and predict in TypeScript, or export a model from TypeScript for use in Python.

Node.js 20+ · [`xgboost-typescript` on npm][lh-pkg] · [Ecosystem][lh-hub]

[Quick start](#quick-start) · [Explain predictions](#explain-predictions) · [Features](https://github.com/Lakehouse-Typescript/xgboost-typescript/blob/main/FEATURES.md) · [Python models](#use-a-model-from-python) · [Training](#train-with-more-control) · [Runtimes](#runtimes) · [License](#license)

## Quick start

To train on a small set of records, start with the classifier below. If you
already have a trained booster, jump to [loading a Python model](#use-a-model-from-python).

Install the package in your project.

```sh
npm install xgboost-typescript
```

Save `predict.mjs` in the same directory and run `node predict.mjs`. The classifier
learns from six rows and prints `yes` for a new visitor.

```js
import { XGBClassifier } from 'xgboost-typescript';

const rows = [
  { age: 24, city: 'Hue', visits: 1 },
  { age: 31, city: 'Hanoi', visits: 7 },
  { age: 45, city: 'Hue', visits: 9 },
  { age: 52, city: 'Da Nang', visits: null },
  { age: 38, city: 'Hanoi', visits: 8 },
  { age: 29, city: 'Da Nang', visits: 2 },
];
const answers = ['no', 'yes', 'yes', 'no', 'yes', 'no'];

const model = new XGBClassifier({ nEstimators: 20, maxDepth: 3, minChildWeight: 0 });
model.fit(rows, answers);

const visitor = [{ age: 40, city: 'Hue', visits: 8 }];
console.log(model.predict(visitor)[0]);
```

In a TypeScript project, construct `new XGBClassifier<string>({ nEstimators: 20, maxDepth: 3, minChildWeight: 0 })`
for these text labels. The default label type is `number`.

For several visitors, pass all their rows to one `model.predict` call.
The predictions follow the input order. Use
`model.predictProba(visitor).toArray()` to see one probability per class
in `model.classes` order. Text columns become categorical features and
`null` represents a missing value.

For two classes, `model.predict(visitor, { threshold: 0.8 })` picks the second class
only when its probability exceeds 80%. A tie goes to the first class. Use the same
cutoff for accuracy with `model.score(rows, answers, undefined, { threshold: 0.8 })`.
The threshold applies to that call only.

With `binary:logitraw`, omitting the threshold follows Python XGBoost and compares
the raw margin to 0.5. Pass `{ threshold: 0.5 }` to compare the probability to 0.5.

### Predict from a data frame

For a `pandas-typescript` frame, select the feature columns and pass the records
to the classifier from the quick start. Keep the visitor ID for joining the
predictions back to the original rows.

```js
import { DataFrame } from 'pandas-typescript';

const batch = DataFrame.fromRecords([{ id: 17, ...visitor[0] }]);
const features = batch.select(['age', 'city', 'visits']).toRecords();
const labels = model.predict(features);
console.log(batch.toRecords().map(({ id }, i) => ({ id, label: labels[i] })));
// [{ id: 17, label: 'yes' }]
```

Any table reader that yields records with the same feature names can supply
the input to `predict`.

## Use a model from Python

Save the model in Python with `booster.save_model("model.ubj")` or `classifier.save_model("model.json")`
and load the file. The format is detected, and models since XGBoost 1.3 are part of the tests.

```ts
import { readFileSync, writeFileSync } from 'node:fs';
import { Booster, DMatrix, train } from 'xgboost-typescript';

// Python writes such a file as well. Here it comes from TypeScript.
const dtrain = new DMatrix([[1, 5], [2, 4], [3, 3], [4, 2]], { label: [1, 2, 3, 4] });
writeFileSync('model.ubj', train({ minChildWeight: 0 }, dtrain, { numBoostRound: 20 }).booster.save());

const booster = Booster.load(readFileSync('model.ubj'));
const predictions = booster.predict([[1.5, 4.5], [3.5, 2.5]]); // Float32Array with a shape
console.log(predictions.shape, predictions[0]);
```

`booster.save()` returns UBJSON bytes and `booster.save('json')` JSON text. XGBoost 3.1 and later opens both in
Python, R, Java and every other language, and predicts the same. Keep the reader of these files at 3.1 or newer.

Classifiers from Python number their classes. Give them names when you load the file:

```ts
import { XGBClassifier } from 'xgboost-typescript';

// Stands for a file from Python.
const file = new XGBClassifier({ minChildWeight: 0 }).fit([[1], [2], [3], [4]], [0, 0, 1, 1]).save();

const model = XGBClassifier.load(file, { classes: ['no', 'yes'] });
model.predict([[1], [4]]); // ['no', 'yes']
```

`XGBClassifier` predicts one label per row. Class names must be distinct and
all strings, all booleans or all whole numbers. For a model with several
independent binary targets, use `Booster.load(file).predict(rows)` to keep
one output per target.

## Train with more control

`DMatrix`, `train`, `cv` and `Booster` follow XGBoost's own interface, with names in camel case.

```ts
import { DMatrix, train, type Params } from 'xgboost-typescript';

const x = Array.from({ length: 400 }, (_, i) => [Math.sin(i), Math.cos(3 * i), i % 7]);
const y = x.map(([a, b, c]) => (a! * b! + c! / 10 > 0.3 ? 1 : 0));
const dtrain = new DMatrix(x.slice(0, 300), { label: y.slice(0, 300) });
const dvalid = new DMatrix(x.slice(300), { label: y.slice(300) });

const params: Params = { objective: 'binary:logistic', evalMetric: ['auc', 'logloss'], maxDepth: 4, learningRate: 0.1 };
const { booster, history, bestIteration } = train(params, dtrain, {
  numBoostRound: 500,
  evals: { train: dtrain, valid: dvalid },
  earlyStoppingRounds: 10,
});

history.valid.logloss; // one score per round
booster.predict(dvalid, { iterationRange: 'best' });
console.log(`best round ${bestIteration}`);
```

`trainAsync`, `cvAsync` and the method `fitAsync` of the estimators take the same options. They let the event loop
run between rounds, so a server keeps answering and a page stays responsive, and stop when an `AbortSignal` says so.
On four cores a round takes about 10 milliseconds for 200,000 rows of 30 columns and 30 to 50 for a million. The
first one also prepares the data: up to 0.4 seconds for the smaller table and 0.8 for the larger one. A worker thread
of your own keeps the event loop free all the time.

```ts
import { XGBClassifier } from 'xgboost-typescript';

const model = new XGBClassifier<string>({ nEstimators: 200, minChildWeight: 0 });
await model.fitAsync([[1], [2], [3], [4]], ['low', 'low', 'high', 'high'], { signal: AbortSignal.timeout(60_000) });
```

Parameter sets written for Python work through a translation:

```ts
import { fromPythonParams } from 'xgboost-typescript';

fromPythonParams({ max_depth: 4, eta: 0.1, colsample_bytree: 0.8 }); // { maxDepth: 4, eta: 0.1, colsampleBytree: 0.8 }
```

### Data

| Input | Example |
| --- | --- |
| Rows of numbers | `[[1, 2], [3, null]]` |
| Records | `[{ age: 31, city: 'Hue' }]` |
| Columns | `{ columns: { age: [31, 45], city: ['Hue', 'Hanoi'] } }` |
| Flat array | `{ data: new Float32Array(6), shape: [2, 3] }` |
| Sparse rows or columns | `{ format: 'csr', indptr, indices, data, shape }` |
| Arrow table | a `Table` of `apache-arrow`, an `arrow-typescript` table, or a DataFusion record batch |

For decimal fields from `arrow-typescript` and DataFusion, the reader applies the
field scale to the integer coefficient before converting to a float32 feature.
For example, a coefficient of `1234n` at scale 2 represents 12.34.

`predict` accepts the same inputs. It matches records, columns and Arrow tables by name, so you can reorder
columns and include extra ones. Keep every feature key and use `null` for a missing value. Models use
`f0`, `f1` and so on as default feature names. Set
`booster.featureNames` once to give them names of your own.

For training, `featureNames` picks the columns to learn from, and `unknownCategories` decides what a category
means that shows up later:

```ts
import { XGBRegressor } from 'xgboost-typescript';

const flats = [
  { id: 1, city: 'Hue', size: 50, price: 110 },
  { id: 2, city: 'Hanoi', size: 80, price: 240 },
  { id: 3, city: 'Hue', size: 120, price: 260 },
  { id: 4, city: 'Hanoi', size: 65, price: 200 },
];
const model = new XGBRegressor({ featureNames: ['city', 'size'], unknownCategories: 'missing', minChildWeight: 0 });
model.fit(flats, flats.map((f) => f.price));

model.categories; // [['Hanoi', 'Hue'], null]
model.predict([{ city: 'Da Nang', size: 70 }]); // a new city counts as a missing value
```

The default validation error identifies each new category. An estimator from a file takes the option in `load`,
a `Booster` in `predict`.

### Large tables

`QuantileDMatrix` keeps one or two bytes per value in place of four, and half of the bytes of sparse data. It sorts
the values into the bins of the `hist` tree method right away, and training gives the same model as with a `DMatrix`.
`fromBatches` reads tables that are larger than the memory, from files, databases or whatever your program can iterate
over:

```ts
import { open, writeFile } from 'node:fs/promises';
import { QuantileDMatrix, train, type DataBatch } from 'xgboost-typescript';

// Stands for a file with many millions of lines.
const flats = Array.from({ length: 1000 }, (_, i) => ({ city: i % 3 ? 'Hue' : 'Hanoi', size: 40 + (i % 90), price: 90 + ((i * 7) % 90) }));
await writeFile('flats.jsonl', flats.map((f) => JSON.stringify(f)).join('\n'));

async function* read(): AsyncGenerator<DataBatch> {
  const file = await open('flats.jsonl');
  let data: typeof flats = [];
  const batch = () => ({ data, label: data.map((f) => f.price) });
  for await (const line of file.readLines()) {
    data.push(JSON.parse(line));
    if (data.length < 300) continue;
    yield batch();
    data = [];
  }
  yield batch();
}

const dtrain = await QuantileDMatrix.fromBatches(read, { featureNames: ['city', 'size'] });
const { booster } = train({ maxDepth: 4 }, dtrain, { numBoostRound: 50 });
booster.predict([{ city: 'Hue', size: 75 }]);
```

The function starts anew for each of three passes: one for sizes and categories, one for the boundaries of the bins
and one for the bins. The rows come in the same order every time, so give a database query an `ORDER BY`. Every batch
brings its rows with their labels, weights and queries, and a query of `qid` may go on in the next batch. Validation
data takes the bins of the training data and is scored as if it still had all its values:

```ts
import { QuantileDMatrix, train } from 'xgboost-typescript';

const x = Array.from({ length: 400 }, (_, i) => [Math.sin(i), Math.cos(3 * i), i % 7]);
const y = x.map(([a, b, c]) => a! * b! + c! / 10);
const dtrain = new QuantileDMatrix(x.slice(0, 300), { label: y.slice(0, 300), maxBin: 64 });
const valid = new QuantileDMatrix(x.slice(300), { label: y.slice(300), ref: dtrain });

train({ maxBin: 64 }, dtrain, { numBoostRound: 100, evals: { valid }, earlyStoppingRounds: 5 });
```

Peak memory of the whole program for 4 million rows and 20 columns, which a `DMatrix` takes as one array of 0.3 GB:

| | Reading the data | Training, 1 thread | Training, 4 threads |
| --- | ---: | ---: | ---: |
| `QuantileDMatrix.fromBatches` | 0.24 GB | 0.44 GB | 0.66 GB |
| `DMatrix` | 0.75 GB | 1.05 GB | 1.45 GB |

The bins stay as they are made. Weights count for their boundaries, so pass them together with the data, and `cv` uses
the bins of the whole table in every fold.

### Cross validation

```ts
import { cv, DMatrix } from 'xgboost-typescript';

const x = Array.from({ length: 300 }, (_, i) => [Math.sin(i), Math.cos(i)]);
const data = new DMatrix(x, { label: x.map(([a]) => (a! > 0.2 ? 1 : 0)) });

const result = cv({ objective: 'binary:logistic' }, data, {
  numBoostRound: 100,
  nfold: 5,
  stratified: true,
  earlyStoppingRounds: 5,
});
result.test.logloss!.mean; // mean score per round
result.test.logloss!.std;
result.bestIteration;
```

The folds are those of the Python package for the same `seed`.

### Callbacks, objectives and metrics of your own

```ts
import { checkpoint, DMatrix, learningRateSchedule, train, type CustomMetric, type CustomObjective } from 'xgboost-typescript';

const x = Array.from({ length: 200 }, (_, i) => [i / 100, (i * 7) % 13]);
const dtrain = new DMatrix(x, { label: x.map(([a, b]) => a! * 3 + b!) });

const squaredError: CustomObjective = (margins, data) => {
  const label = data.label!;
  return { grad: margins.map((m, i) => m - label[i]!), hess: margins.map(() => 1) };
};
const largestError: CustomMetric = (predictions, data) => {
  const label = data.label!;
  return predictions.reduce((worst, p, i) => Math.max(worst, Math.abs(p - label[i]!)), 0);
};

const { history } = train({ maxDepth: 3 }, dtrain, {
  numBoostRound: 40,
  evals: { train: dtrain },
  customObjective: squaredError,
  customMetrics: { largestError },
  callbacks: [
    learningRateSchedule((round) => 0.3 * 0.99 ** round),
    checkpoint(10, (booster, round) => console.log(`round ${round}: ${booster.save().length} bytes`)),
  ],
});
history.train.largestError;
```

## Explain predictions

```ts
import { XGBRegressor } from 'xgboost-typescript';

const columns = { size: [50, 80, 120, 65, 95, 140], floor: [1, 3, 2, 5, 4, 1] };
const model = new XGBRegressor({ nEstimators: 30, minChildWeight: 0 }).fit({ columns }, [110, 190, 260, 170, 220, 280]);

const shap = model.predictContributions({ columns }); // rows × (features + 1), every row adds up to its prediction
shap.toArray(2); // the same as number[][]
shap.row(0); // what `size` and `floor` add for the first flat, then the average
model.predictInteractions({ columns }).shape; // [6, 3, 3]

const { booster } = model;
booster.featureImportance('total_gain'); // { size: …, floor: … }
booster.dump()[0]; // the first tree as text
booster.treeTable(); // all nodes as objects
```

For classifiers the values add up to the margin, the log-odds that `predictMargin` returns.

## Ranking and survival

```ts
import { DMatrix, train, XGBRanker } from 'xgboost-typescript';

const documents = Array.from({ length: 60 }, (_, i) => [(i * 7) % 11, i % 5]);
const relevance = documents.map(([a]) => (a! > 7 ? 2 : a! > 4 ? 1 : 0));
const qid = documents.map((_, i) => Math.floor(i / 10)); // six queries with ten documents each
const ranker = new XGBRanker({ objective: 'rank:ndcg', nEstimators: 20 }).fit(documents, relevance, { qid });
ranker.score(documents, relevance, { qid }); // ndcg

const patients = new DMatrix([[61], [48], [70], [55]], {
  labelLowerBound: [12, 30, 5, 24],
  labelUpperBound: [12, Infinity, 5, Infinity], // Infinity: still alive when the study ended
});
train({ objective: 'survival:aft', aftLossDistribution: 'logistic', minChildWeight: 0 }, patients);
```

## What is included

| | |
| --- | --- |
| Boosters | `gbtree` with `hist`, `approx` and `exact`, dropout (DART), boosted random forests (`numParallelTree`), and `gblinear`, which XGBoost is going to retire |
| Regression | squared, absolute, Huber, logistic, gamma, Tweedie, Poisson, quantile and expectile loss, normal distribution, several targets |
| Classification | two classes, many classes, several labels per row |
| Ranking | `rank:ndcg`, `rank:map`, `rank:pairwise`, unbiased learning from clicks |
| Survival | accelerated failure time, Cox |
| Trees | one per output or with vector leaves, depth-wise or loss-guided growth, monotone and interaction constraints |
| Features | numbers, categories, missing values, sparse data, feature weights, tables in batches |
| Metrics | all of XGBoost, for example `rmse`, `mape`, `logloss`, `auc`, `aucpr`, `ndcg@5`, `map`, `aft-nloglik` |
| Explanation | SHAP and interaction values, five kinds of importance, text, JSON and Graphviz dumps |

A random forest is a single round of many trees:

```ts
import { XGBRegressor } from 'xgboost-typescript';

const forest = new XGBRegressor({ nEstimators: 1, numParallelTree: 100, learningRate: 1, subsample: 0.8, colsampleBynode: 0.8 });
```

Training runs on the processor of one machine, with the data or its bins in memory. Rows come from arrays, records
and tables of your program, all at once or in batches, so every reader of CSV, Parquet or a database fits. For GPUs,
clusters, bins on disk and plots there is the Python package, and models move freely between the two.

Errors are of the class `XGBoostError` with a stable `code` such as `ERR_INVALID_PARAMETER` or
`ERR_FEATURE_MISMATCH`. A misspelled parameter or option comes back with the name you probably meant.

## Checked against XGBoost

The test suite replays 511 problems recorded with XGBoost 3.5.0 and compares every bit: model files, the
training configuration, predictions, SHAP values, metrics, dumps and log lines. Among them are models
written by XGBoost 1.3, 1.7, 2.1 and 3.0. The folder `reference` of the source code records as many new problems
as you like.

XGBoost runs on one thread and with the math functions of V8 for these recordings. Several threads or the
math library of another system change the last digits of its results, and this package then agrees up to
those digits. Its own results are the same for every number of threads and in every runtime.

## Made for TypeScript

A few things are more convenient than in Python:

- Training is quiet by default. `verboseEval` and `verbose` turn the log on.
- `XGBClassifier` takes whole numbers, strings or booleans as labels and returns them from `predict`. The labels
  are part of the model, so `classifier.booster` and its files know them as well.
- The scores in `evalsResult` are the ones the finished model reaches on the same rows.
- `survival:aft` is scored with the `aftLossDistributionScale` of the model by default, the same as with
  `evalMetric: 'aft-nloglik'`.
- Early stopping on a metric of your own takes `maximize`, so it always knows which direction is better.
- Continuing the training of a model looks for a new best round. A classifier keeps its classes, also when the new
  rows show only some of them.
- Changing one parameter during the training, like the learning rate, leaves all others as they are.
- Callbacks all run in every round, also when one of them ends the training.
- Linear ranking models give every row the weight of its query. After early stopping a notice tells how many rounds
  give the best linear model.
- `setParams` and `loadConfig` apply all settings or none, so a rejected value leaves the model as it was.
- A `QuantileDMatrix` made with `ref` scores new categories and values beyond the training data like a `DMatrix`, and a
  notice identifies any difference between its bins and the model’s bins.
- Labels with several columns go through `train`, for example with `binary:logistic`.
- Random forests are one round of `numParallelTree` trees.

## Speed

Node and Bun automatically parallelize training and prediction for large datasets. By default up to 8
cores share the work when it is worth it. `nthread` sets another number, and `-1` takes all cores:

```ts
import { DMatrix, train } from 'xgboost-typescript';

const data = new DMatrix([[1, 5], [2, 4], [3, 3], [4, 2]], { label: [1, 2, 3, 4] });
train({ nthread: 4 }, data); // the same model as with one thread, bit by bit
```

Threads share tables of up to 4 GB per array. One thread trains larger ones, with the same results.

Small WebAssembly kernels with SIMD build the histograms, pass rows through the trees and compute SHAP values.
Pages that restrict WebAssembly use the JavaScript implementation and produce the same results.

Milliseconds on a machine with four cores, including the preparation of the data:

| Data | Task | This package, 1 thread | XGBoost, 1 thread | This package, 4 threads | XGBoost, 4 threads |
| --- | --- | ---: | ---: | ---: | ---: |
| 20,000 × 100, 20% missing | 50 rounds of training | 1,580 | 1,800 | 580 | 560 |
| | predict all rows | 39 | 45 | 22 | 12 |
| | SHAP values of 2,000 rows | 184 | 134 | 56 | 36 |
| 200,000 × 30 | 50 rounds of training | 1,490 | 1,730 | 580 | 510 |
| | predict all rows | 139 | 125 | 50 | 43 |
| | SHAP values of 2,000 rows | 169 | 141 | 56 | 37 |
| 1,000,000 × 28 | 20 rounds of training | 3,860 | 5,130 | 1,300 | 1,600 |
| | predict all rows | 314 | 405 | 146 | 158 |
| | SHAP values of 2,000 rows | 68 | 56 | 21 | 15 |
| one row × 30 | predict | 0.007 | 0.046 | | |

Sixteen other kinds of training, from exact and deep trees and ranking to linear models, vector leaves and 30,000
sparse columns, take between 0.5 and 1.5 times as long as the native library on one thread, and between 0.5 and 1.7
times on four.
`reference/speed` in the source code repeats all measurements on your machine.

## Runtimes

Node 20 and later, Deno, Bun and all current browsers. One and the same model comes out of Chromium, Firefox,
WebKit, Linux, Windows and ARM64. Threads work in Bun and since Node 20.16, everything else runs on one thread.
A server that is bundled into one file keeps its threads when the package stays external, for example with
`--external:xgboost-typescript`.

The package is an ES module that also loads with `require` since Node 20.19. The types work with TypeScript 5
and later.

## Bound tree growth

With `treeMethod: 'hist'`, `maxDepth: 3` and `maxLeaves: 5`, a tree can
have at most five leaves and each path can have at most three splits.
`growPolicy: 'depthwise'` prioritizes shallow nodes. `'lossguide'` prioritizes
the largest improvement, so a promising branch can reach depth three first.

A zero value removes that particular ceiling for histogram trees. For
example, `maxDepth: 0, maxLeaves: 16` lets gain guide the shape within
sixteen leaves. `maxLeaves: 0, maxDepth: 4` keeps the depth ceiling.
The exact tree method requires a positive depth.

## Keep feature order across a save and load

The UBJ bytes carry the feature order and category vocabulary. Set the policy for new categories when loading the estimator. Object rows can provide keys in either order. For positional inputs follow `featureNames`.

```ts
import assert from 'node:assert/strict';
import { XGBRegressor } from 'xgboost-typescript';

const model = new XGBRegressor({ featureNames: ['city', 'size'], minChildWeight: 0 });
model.fit([{ city: 'Hue', size: 50 }, { city: 'Hanoi', size: 80 }], [110, 240]);
const bytes = model.save();
const restored = XGBRegressor.load(bytes, { unknownCategories: 'missing' });
assert.deepEqual(restored.featureNames, ['city', 'size']);
assert.deepEqual(restored.categories, [['Hanoi', 'Hue'], null]);
assert.deepEqual(restored.predict([{ size: 50, city: 'Hue' }]), model.predict([{ city: 'Hue', size: 50 }]));
console.log(restored.featureNames, restored.categories);
```

## Handle errors

Import `XGBoostError` and `isXGBoostError` from `xgboost-typescript` or
`xgboost-typescript/errors`. Use `isXGBoostError(error, 'ERR_INVALID_DATA')`
to narrow a caught value and its `code` in TypeScript. The guard checks the
error class and the exact code.

## Compare dense and sparse input

Train on the same values in several input formats. The matrix fixtures
compare models, pair shuffled sparse indices with their values and check that
prediction preserves borrowed arrays.

```sh
npm ci
node --experimental-strip-types --test test/dmatrix.test.ts
```

## License

Apache-2.0. A port of [XGBoost](https://github.com/dmlc/xgboost) by the XGBoost contributors, see `NOTICE`.

[lh-pkg]: https://www.npmjs.com/package/xgboost-typescript
[lh-hub]: https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs
