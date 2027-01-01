# Comparison with XGBoost

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [Features](../FEATURES.md) · [Guide](../GUIDE.md)

These scripts record random problems with the real XGBoost and replay them with this package. A case is
the same when model files, configuration, predictions, SHAP values, metrics, dumps and log lines agree in
every bit.

```bash
python -m venv venv && venv/bin/pip install xgboost==3.5.0 pandas scikit-learn scipy
```

```bash
reference/math/build.sh
```

```bash
reference/soak.sh "$PWD/venv/bin/python" core.py 1 20 150 runs
```

```bash
reference/soak.sh "$PWD/venv/bin/python" api.py 1 20 150 runs
```

| File | Purpose |
| --- | --- |
| `core.py` | Training runs with random data, objectives, tree methods and parameters, with `--wide` for many sparse columns, `--extreme` for models that leave the range of numbers, `--few-histograms` for a small `max_cached_hist_node` and `--linear` for linear models only |
| `batches.py` | The training runs of `core.py` on a `QuantileDMatrix` that comes in batches, with the same options |
| `arrow.mjs` | Compares sliced Arrow batches and IPC files and streams with named columns. Run `node reference/arrow.mjs` after `npm run build` with `arrow-typescript` installed. |
| `api.py` | Programs with data frames, callbacks, cross validation and estimators |
| `updates.py` | Sequences of tree updaters, updated models and dropout |
| `math/` | The math functions of V8 as a library, so that both sides compute `exp` and `log` alike |
| `record.sh` | Records one seed, also past cases that end the process |
| `soak.sh` | Records and compares many seeds, and keeps those with differences |
| `compare.ts` | Compares recorded cases and prints what differs, with `--threads 3` on that many threads |
| `pack.ts` | Compresses cases for `test/fixtures` |
| `speed/` | The benchmarks of the main README: `reference.py` and `library.ts`, `tasks.py` and `tasks.ts` |

`soak.sh` takes the interpreter, the generator, the first and last seed, the cases per seed and a folder.
`THREADS=3 reference/soak.sh …` compares every case once more on that many threads. The training benchmarks take the number
of threads as their last argument.

Run `node reference/speed/auc.ts` to time binary and weighted multiclass evaluation with AUC and AUCPR.
Run `node reference/speed/ranking.ts` to time ranking evaluation on generated queries with tied scores.
Both scripts print the median of nine runs after warmup and the score for each metric.
