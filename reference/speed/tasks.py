"""Times XGBoost on the tasks of `tasks.json` and writes their data for `tasks.ts`.

Usage: python tasks.py FOLDER [THREADS]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import xgboost as xgb

folder = Path(sys.argv[1])
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
folder.mkdir(exist_ok=True)
rng = np.random.default_rng(9)
ROWS, COLS = 50_000, 20

numbers = rng.normal(size=(ROWS, COLS)).astype(np.float32)
signal = numbers[:, 0] * numbers[:, 1] + np.sin(2 * numbers[:, 2]) + numbers[:, 3] / 2 + rng.normal(size=ROWS) * 0.3
categories = np.concatenate([np.floor(np.abs(numbers[:, :5]) * 20), numbers[:, 5:]], 1).astype(np.float32)
sparse = sp.random(10_000, 30_000, density=0.003, format="csr", random_state=3, dtype=np.float32)
labels = {
    "signal": signal,
    "classes": np.digitize(signal, [-1.5, -0.8, -0.3, 0, 0.3, 0.8, 1.5]),
    "targets": np.stack([signal, signal * 2 + numbers[:, 4], numbers[:, 5] - signal], 1),
    "sparse": np.asarray(sparse[:, :300].sum(axis=1)).ravel() + rng.normal(size=10_000) * 0.1,
}
labels = {k: v.astype(np.float32) for k, v in labels.items()}
for name, values in {"numbers": numbers, "categories": categories, "values": sparse.data, **labels}.items():
    values.astype(np.float32).tofile(folder / f"{name}.f32")
sparse.indices.astype(np.int32).tofile(folder / "indices.i32")
sparse.indptr.astype(np.int32).tofile(folder / "indptr.i32")

for task in json.loads(Path(__file__).with_name("tasks.json").read_text()):
    data = task.get("data", "numbers")
    x = {"numbers": numbers, "categories": categories, "sparse": sparse}[data]
    y = labels["sparse" if data == "sparse" else task.get("label", "signal")]
    types = ["c"] * 5 + ["q"] * 15 if data == "categories" else None
    fastest = np.inf
    for _ in range(4):
        start = time.perf_counter()
        matrix = xgb.DMatrix(x, y, feature_types=types, nthread=threads)
        if "group" in task:
            matrix.set_group(np.full(ROWS // task["group"], task["group"]))
        xgb.train({"nthread": threads, "verbosity": 0, **task["params"]}, matrix, task["rounds"])
        fastest = min(fastest, time.perf_counter() - start)
    print(f"{task['name']}: {fastest * 1000:.0f} ms", flush=True)
