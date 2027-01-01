# XGBoost TypeScript

Train gradient-boosted trees in Node.js or a browser to classify records or predict numeric values. Use SHAP to see how each feature affects a prediction. Exchange models with Python using JSON or UBJSON.

Node.js 20+ · [`xgboost-typescript` on npm](https://www.npmjs.com/package/xgboost-typescript) · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Compare input formats](#compare-input-formats) · [Features](https://github.com/Lakehouse-Typescript/xgboost-typescript/blob/main/FEATURES.md) · [Model training and Python interoperability](https://github.com/Lakehouse-Typescript/xgboost-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Notices](NOTICE)

## Quick start

Train a classifier on six visitors’ responses, then predict a seventh visitor’s answer from age, city and visit count.

```sh
npm install xgboost-typescript
```

Save this as `predict.mjs` and run `node predict.mjs`.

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

For the visitor from Hue with eight visits, the prediction is `yes`.

- Text columns such as `city` become categorical features. Use `null` for empty fields.
- In TypeScript, use `XGBClassifier<string>` for text labels.
- For probabilities, call `model.predictProba(visitor).toArray()`. The columns follow the order in `model.classes`.

## TypeScript examples

[Load a Python model](https://github.com/Lakehouse-Typescript/xgboost-typescript/blob/main/GUIDE.md#use-a-model-from-python) · [Train with validation](https://github.com/Lakehouse-Typescript/xgboost-typescript/blob/main/GUIDE.md#train-with-more-control) · [Explain predictions](https://github.com/Lakehouse-Typescript/xgboost-typescript/blob/main/GUIDE.md#explain-predictions) · [Ranking and survival](https://github.com/Lakehouse-Typescript/xgboost-typescript/blob/main/GUIDE.md#ranking-and-survival) · [Runtimes](https://github.com/Lakehouse-Typescript/xgboost-typescript/blob/main/GUIDE.md#runtimes)

<details>
<summary>Translate Python parameters</summary>

```ts
import { fromPythonParams } from 'xgboost-typescript';

console.log(fromPythonParams({ max_depth: 4, eta: 0.1, colsample_bytree: 0.8 })); // { maxDepth: 4, eta: 0.1, colsampleBytree: 0.8 }
```

</details>

<details>
<summary>Train asynchronously with a deadline</summary>

```ts
import { XGBClassifier } from 'xgboost-typescript';

const model = new XGBClassifier<string>({ nEstimators: 200, minChildWeight: 0 });
await model.fitAsync([[1], [2], [3], [4]], ['low', 'low', 'high', 'high'], { signal: AbortSignal.timeout(60_000) });
```

</details>

<details>
<summary>Predict class probabilities</summary>

```ts
import { XGBClassifier } from 'xgboost-typescript';

const model = new XGBClassifier({ minChildWeight: 0 }).fit([[1], [2], [3], [4]], [0, 0, 1, 1]);
console.log(model.classes, model.predictProba([[3]]).toArray());
```

</details>

<details>
<summary>Save and restore a model in memory</summary>

```ts
import { XGBRegressor } from 'xgboost-typescript';

const model = new XGBRegressor({ minChildWeight: 0 }).fit([[1], [2], [3]], [2, 4, 6]);
console.log(XGBRegressor.load(model.save()).predict([[2]]));
```

</details>

<details>
<summary>Explain a prediction with SHAP</summary>

```ts
import { XGBRegressor } from 'xgboost-typescript';

const model = new XGBRegressor({ minChildWeight: 0 }).fit([[1], [2], [3]], [2, 4, 6]);
console.log(model.predictContributions([[2]]).row(0));
```

</details>

<details>
<summary>Configure a random forest</summary>

```ts
import { XGBRegressor } from 'xgboost-typescript';

const forest = new XGBRegressor({ nEstimators: 1, numParallelTree: 100, learningRate: 1, subsample: 0.8, colsampleBynode: 0.8 });
```

</details>

<details>
<summary>Set the training thread count</summary>

```ts
import { DMatrix, train } from 'xgboost-typescript';

const data = new DMatrix([[1, 5], [2, 4], [3, 3], [4, 2]], { label: [1, 2, 3, 4] });
train({ nthread: 4 }, data); // the same model as with one thread, bit by bit
```

</details>

<details>
<summary>Inspect a decision tree</summary>

```ts
import { XGBRegressor } from 'xgboost-typescript';

const model = new XGBRegressor({ nEstimators: 1, minChildWeight: 0 }).fit([[1], [2], [3]], [2, 4, 6]);
console.log(model.booster.dump()[0]);
```

</details>

## Compare input formats

The [columnar training example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#train-on-columns) trains with Arrow chunks and a sliced DataFusion batch. Compare both sets of predictions with the plain-array result, including the row with a missing value.

## Run the example locally

From the repository root, run `npm run demo` after installing dependencies to try the [local example](examples/quickstart.mjs). The classifier predicts `yes` for the seventh visitor.

## Install from source

Run these commands from the repository root to test the package in a temporary project. The final command prints `XGBClassifier`, confirming that the installed package exports it.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { XGBClassifier } from 'xgboost-typescript'; console.log(XGBClassifier.name)")
```
