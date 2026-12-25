"""Random runs with sequences of tree updaters, updated models and dropout, recorded with the real XGBoost.

Prints one JSON object per case. The replay lives in `test/support/updates.ts`.

Usage: python updates.py SEED COUNT [--start N] [--max-rows N]
"""

import argparse
import base64
import json
import sys
import warnings

import numpy as np
import xgboost as xgb

SEQUENCES = [
    "grow_quantile_histmaker,prune", "grow_histmaker,prune", "grow_colmaker,prune", "grow_colmaker", "grow_histmaker",
    "grow_colmaker,refresh", "grow_quantile_histmaker,refresh,prune", "grow_quantile_histmaker,prune,refresh",
    "grow_colmaker,prune,prune", "prune", "refresh", "grow_quantile_histmaker,grow_colmaker",
    "grow_colmaker,grow_quantile_histmaker",
]
UPDATES = ["prune", "refresh", "refresh,prune", "prune,refresh", "grow_colmaker"]


def encode(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


def record(seed, index, max_rows):
    rng = np.random.default_rng([seed, index])
    rows, cols = int(rng.integers(20, max_rows)), int(rng.integers(1, 7))
    x = np.round(rng.normal(size=(rows, cols)), int(rng.integers(1, 6))).astype(np.float32)
    y = (x[:, 0] + rng.normal(size=rows) * 0.5 > 0).astype(np.float32)
    if rng.random() < 0.5:
        x[rng.random(x.shape) < 0.2] = np.nan
    params = {
        "objective": str(rng.choice(["binary:logistic", "reg:squarederror", "count:poisson"])),
        "nthread": 1,
        "seed": int(rng.integers(0, 1000)),
        "max_depth": int(rng.integers(1, 7)),
        "gamma": float(np.round(rng.random() * 2, 2)) if rng.random() < 0.6 else 0.0,
        "eta": float(np.round(rng.random() * 0.9 + 0.05, 2)),
        "min_child_weight": float(rng.integers(0, 4)),
        "subsample": float(rng.choice([1, 0.7])),
        "colsample_bynode": float(rng.choice([1, 0.6])),
    }
    kind = str(rng.choice(["sequence", "update", "dropout"]))
    rounds = int(rng.integers(1, 6))
    out = {"id": f"{seed}/{index}", "kind": kind, "rows": rows, "x": encode(x), "y": encode(y), "rounds": rounds, "params": params}
    try:
        data = xgb.DMatrix(x, y)
        if kind == "sequence":
            params["updater"] = str(rng.choice(SEQUENCES))
        if kind == "dropout":
            params.update(
                booster="dart",
                rate_drop=float(np.round(rng.random(), 2)),
                skip_drop=float(rng.choice([0, 0.3])),
                one_drop=int(rng.integers(0, 2)),
                sample_type=str(rng.choice(["uniform", "weighted"])),
                normalize_type=str(rng.choice(["tree", "forest"])),
            )
        booster = xgb.train(params, data, rounds)
        if kind == "update":
            changed = {
                "process_type": "update",
                "updater": str(rng.choice(UPDATES)),
                "gamma": float(np.round(rng.random() * 6, 2)),
                "refresh_leaf": int(rng.integers(0, 2)),
            }
            label = np.roll(y, 3)
            out.update(update=changed, label=encode(label))
            data = xgb.DMatrix(x, label)
            booster = xgb.train({**params, **changed}, data, rounds, xgb_model=booster)
        model = base64.b64encode(bytes(booster.save_raw("ubj"))).decode()
        values = [encode(booster.predict(data))]
        if kind == "dropout":
            part = xgb.DMatrix(x[: rows // 2])
            for target, margin in ((part, False), (part, True), (data, False)):
                values.append(encode(booster.predict(target, training=True, output_margin=margin)))
        out.update(model=model, values=values)
    except (xgb.core.XGBoostError, ValueError) as e:
        out["error"] = str(e).split("\n")[0]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=400)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    xgb.set_config(verbosity=0)
    for index in range(args.start, args.count):
        print("CASE", index, file=sys.stderr, flush=True)
        print(json.dumps(record(args.seed, index, args.max_rows)), flush=True)


main()
