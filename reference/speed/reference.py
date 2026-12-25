"""Creates the benchmark data and times the Python package of XGBoost.

Usage: python reference.py FOLDER [THREADS]
"""

import os
import sys
import time

import numpy as np
import xgboost as xgb

SETS = {"wide": (20_000, 100, 0.2, 50), "medium": (200_000, 30, 0.0, 50), "large": (1_000_000, 28, 0.0, 20)}


def create(folder, name, rows, cols, missing):
    rng = np.random.default_rng(rows)
    x = rng.normal(size=(rows, cols)).astype(np.float32)
    score = x[:, 0] * x[:, 1] + np.sin(2 * x[:, 2]) + 0.5 * x[:, 3] ** 2 + x[:, 4:10].sum(axis=1) * 0.3
    y = (score + rng.normal(size=rows) * 0.5 > np.median(score)).astype(np.float32)
    x[rng.random(x.shape) < missing] = np.nan
    x.tofile(os.path.join(folder, f"{name}.x"))
    y.tofile(os.path.join(folder, f"{name}.y"))
    return x, y


def best(run, times):
    out = []
    for _ in range(times):
        start = time.perf_counter()
        result = run()
        out.append(time.perf_counter() - start)
    return min(out) * 1000, result


def main():
    folder = sys.argv[1]
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    os.makedirs(folder, exist_ok=True)
    for name, (rows, cols, missing, rounds) in SETS.items():
        x, y = create(folder, name, rows, cols, missing)
        params = {"objective": "binary:logistic", "nthread": threads}

        def fit():
            return xgb.train(params, xgb.DMatrix(x, y, nthread=threads), rounds)

        train, booster = best(fit, 5)
        predict, _ = best(lambda: booster.predict(xgb.DMatrix(x, nthread=threads)), 5)
        few = x[:2000]
        shap, _ = best(lambda: booster.predict(xgb.DMatrix(few), pred_contribs=True), 5)
        single = best(lambda: [booster.inplace_predict(x[i : i + 1]) for i in range(500)], 5)[0] / 500
        print(f"{name}: train {train:.0f} ms, predict {predict:.0f} ms, shap {shap:.0f} ms, one row {single:.4f} ms")


main()
