"""Random programs for the public API, recorded with the Python package of XGBoost.

Usage: python api.py SEED COUNT [--start N] [--max-rows N] > cases.jsonl

Covers data frames with text and integer categories, sparse and dense arrays, constraints by feature
name, custom objectives and metrics, callbacks, early stopping, continued training, cross validation
and the scikit-learn estimators.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb

from core import decimal

WORDS = ["Huế", "Hà Nội", "saigon", "Da Nang", "a", "B", "b", "z", "Ä", "10", "9", "", "x y", "🚀", "ﬀ", "Zebra"]
KINDS = ["float", "float", "int", "bool", "text", "code"]
OBJECTIVES = [
    "reg:squarederror", "binary:logistic", "multi:softprob", "multi:softmax", "count:poisson", "reg:absoluteerror",
    "rank:ndcg", "rank:map", "rank:pairwise", "binary:logitraw", "reg:gamma", "reg:tweedie", "reg:quantileerror",
    "reg:pseudohubererror",
]
METRICS = {
    "reg": ["rmse", "mae", "mape"],
    "binary": ["logloss", "error", "auc", "aucpr"],
    "multi": ["mlogloss", "merror", "auc"],
    "rank": ["ndcg@5", "map", "pre@3"],
    "count": ["poisson-nloglik", "rmse"],
}


def number(v):
    v = float(v)
    return v if math.isfinite(v) else str(v)


def tensor(a):
    a = np.asarray(a)
    return {"shape": list(a.shape), "data": [number(v) for v in a.astype(np.float64).ravel()]}


def plain(v):
    """A frame value as JSON, missing values become null."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def model(booster, config=True):
    out = {
        "json": bytes(booster.save_raw("json")).decode(),
        "rounds": booster.num_boosted_rounds(),
        "attributes": booster.attributes(),
    }
    if config:
        out["config"] = booster.save_config()
    return out


def history(h):
    return {data: {metric: [number(v) for v in values] for metric, values in m.items()} for data, m in h.items()}


def tree_table(booster):
    def cell(v, column):
        if isinstance(v, (str, list)) or v is None:
            return v
        if pd.isna(v) and (not isinstance(v, float) or column == "Split"):
            return None
        return number(v)

    t = booster.trees_to_dataframe()
    return [[cell(v, name) for v, name in zip(row, t.columns)] for row in t.itertuples(index=False)]


# Doubles on both sides, the arithmetic is the same in every language.
def custom_objective(margin, dtrain):
    r = margin.astype(np.float64) - dtrain.get_label().astype(np.float64)
    return r / (1 + np.abs(r)), 1 / (1 + np.abs(r)) ** 2


def custom_metric(margin, dtrain):
    return "largest", float(np.max(margin))


class Case:
    def __init__(self, seed, index, max_rows):
        rng = self.rng = np.random.default_rng([seed, index])
        self.out = {"id": f"{seed}/{index}"}
        self.n = int(rng.choice([n for n in (30, 120, 400) if n <= max_rows]))
        self.objective = self.pick(OBJECTIVES)
        self.family = self.objective.split(":")[0]
        self.layout = self.pick(["frame", "frame", "frame", "dense", "csr", "csc"])
        cols = int(rng.integers(1, 6))
        self.kinds = [self.pick(KINDS) if self.layout == "frame" else "float" for _ in range(cols)]
        self.names = [f"c{j}" if self.chance(0.8) else f"tên {j}" for j in range(cols)]
        self.weights = rng.normal(size=cols)
        plain_regression = self.objective in ("reg:squarederror", "reg:pseudohubererror", "binary:logistic")
        self.targets = 2 if plain_regression and self.chance(0.15) else 1
        self.linear = self.targets == 1 and self.family != "rank" and self.all_numeric() and self.chance(0.15)
        self.choose_params()

    def pick(self, values):
        return values[int(self.rng.integers(len(values)))]

    def chance(self, p):
        return self.rng.random() < p

    def all_numeric(self):
        return not any(k in ("text", "code") for k in self.kinds)

    # ---------------------------------------------------------------- data

    def column(self, n, kind):
        rng = self.rng
        if kind == "float":
            v = rng.normal(size=n)
            if self.chance(0.3):
                v = np.round(v, 1)
            if self.chance(0.4):
                v[rng.random(n) < 0.2] = np.nan
            return v
        if kind == "int":
            return rng.integers(-20, 50, n)
        if kind == "bool":
            return rng.random(n) < 0.4
        if kind == "code":
            return rng.choice(rng.integers(-5, 2000, int(rng.integers(2, 12))), n)
        k = int(rng.integers(2, len(WORDS)))
        v = rng.choice(WORDS[:k] if self.chance(0.5) else WORDS[-k:], n).astype(object)
        if self.chance(0.4):
            v[rng.random(n) < 0.1] = None
        return v

    def frame(self, n, known=None):
        """A data frame. Categories come from `known`, the columns the model is trained on."""
        columns, raw = {}, {}
        for kind, name in zip(self.kinds, self.names):
            v = self.column(n, kind)
            if known and kind in ("text", "code"):
                values = [w for w in known[name] if w is not None]
                v = np.array([values[int(j)] for j in self.rng.integers(0, len(values), n)], dtype=v.dtype)
            raw[name] = [plain(w) for w in v]
            columns[name] = pd.Categorical(v) if kind in ("text", "code") else v
        return pd.DataFrame(columns), raw

    def limit(self, df, raw, known):
        """Keeps numbers inside the training range.

        The estimators of the reference round validation data to the training bins, their scores
        differ from those of the finished model outside of this range.
        """
        for kind, name in zip(self.kinds, self.names):
            if kind in ("float", "int"):
                df[name] = df[name].clip(upper=known[name].max())
                raw[name] = [plain(w) for w in df[name]]

    def signal(self, df):
        s = np.zeros(len(df))
        for weight, name in zip(self.weights, df.columns):
            v = df[name]
            if isinstance(v.dtype, pd.CategoricalDtype):
                x = v.cat.codes.to_numpy() % 3 - 1.0
            else:
                x = np.nan_to_num(v.to_numpy().astype(float)) / (10.0 if v.dtype.kind == "i" else 1.0)
            s += weight * x
        return s + self.rng.normal(size=len(df)) * 0.3

    def labels(self, s):
        objective = self.objective
        if self.family == "binary":
            y = (s > np.median(s)).astype(int)
        elif self.family == "multi":
            y = np.digitize(s, np.quantile(s, [0.3, 0.6]))
        elif self.family == "rank":
            y = np.clip(np.digitize(s, np.quantile(s, [0.4, 0.7, 0.9])), 0, 3)
            metrics = self.params.get("eval_metric", [])
            if objective == "rank:map" or any(m.startswith(("map", "pre")) for m in metrics):
                y = (y > 1).astype(int)
        elif objective in ("count:poisson", "reg:gamma", "reg:tweedie"):
            y = np.exp(np.clip(s, -3, 3)) + 0.01
        else:
            y = s
        return y if self.targets == 1 else np.stack([y, y[::-1]], 1)

    def arrange(self, df):
        if self.layout == "frame":
            return df
        x = df.to_numpy(dtype=np.float64)
        if self.layout == "dense":
            return x
        row, col = np.nonzero(~np.isnan(x))
        return sp.coo_matrix((x[row, col], (row, col)), shape=x.shape).asformat(self.layout)

    # ---------------------------------------------------------------- parameters

    def maybe(self, name, values, p=0.4):
        if self.chance(p):
            self.params[name] = decimal(self.rng, values)

    def choose_params(self):
        rng, names, kinds = self.rng, self.names, self.kinds
        p = self.params = {"objective": self.objective, "nthread": 1, "seed": int(rng.integers(0, 100))}
        if self.objective == "reg:quantileerror":
            p["quantile_alpha"] = self.pick([0.5, [0.2, 0.8]])
        if self.family == "multi":
            p["num_class"] = 3
        if self.chance(0.5):
            pool = METRICS[self.family]
            p["eval_metric"] = [pool[int(k)] for k in rng.permutation(len(pool))[: int(rng.integers(1, len(pool) + 1))]]
        if self.linear:
            p["booster"] = "gblinear"
            p["updater"] = self.pick(["shotgun", "coord_descent"])
            p["feature_selector"] = "cyclic"
            self.maybe("eta", [0.05, 0.5])
            self.maybe("lambda", [0.0, 0.5])
            return
        self.maybe("max_depth", [1, 2, 3, 5, 8])
        self.maybe("eta", [0.05, 0.1, 0.5, 1.0])
        self.maybe("lambda", [0.0, 0.5, 3.0])
        self.maybe("alpha", [0.0, 0.5])
        self.maybe("min_child_weight", [0.0, 0.1, 5.0])
        self.maybe("subsample", [0.5, 0.8])
        self.maybe("colsample_bytree", [0.5, 0.8])
        self.maybe("tree_method", ["hist", "approx", "exact"])
        self.maybe("max_bin", [8, 64])
        self.maybe("gamma", [0.1, 1.0])
        self.maybe("num_parallel_tree", [2], 0.15)
        self.maybe("grow_policy", ["lossguide"], 0.2)
        self.maybe("max_leaves", [6], 0.2)
        self.maybe("max_cat_to_onehot", [2, 5])
        self.maybe("max_cat_threshold", [4])
        self.maybe("rate_drop", [0.3], 0.1)
        if p.get("tree_method") == "exact" and not self.all_numeric():
            p["tree_method"] = "hist"
        if self.targets > 1 and p.get("tree_method", "hist") == "hist" and "alpha" not in p:
            self.maybe("multi_strategy", ["multi_output_tree"], 0.5)
        if p.get("tree_method") != "exact":
            self.maybe("colsample_bynode", [0.6])
        if "multi_strategy" in p or self.layout != "frame":
            return
        if self.chance(0.2):
            signs = {n: int(rng.integers(-1, 2)) for n, k in zip(names, kinds) if k in ("float", "int")}
            p["monotone_constraints"] = signs or {names[0]: 0}
        if self.chance(0.2) and p.get("tree_method") not in ("exact", "approx"):
            order = [names[int(i)] for i in rng.permutation(len(names))]
            p["interaction_constraints"] = [order[:2], order[2:]] if len(order) > 2 else [order]

    # ---------------------------------------------------------------- run

    def record(self):
        rng, out = self.rng, self.out
        x, raw = self.frame(self.n)
        xv, rawv = self.frame(max(20, self.n // 3), raw)
        y, yv = self.labels(self.signal(x)), self.labels(self.signal(xv))
        info, infov = {}, {}
        ranking = self.family == "rank"
        if ranking:
            for i, labels in ((info, y), (infov, yv)):
                i["qid"] = np.sort(rng.integers(0, max(2, len(labels) // 12), len(labels)))
        if self.chance(0.3):
            size = len(np.unique(info["qid"])) if ranking else self.n
            info["weight"] = np.round(rng.random(size) + 0.1, 3)
        kinds = ["train", "cv"]
        if self.targets == 1 or self.family != "binary":
            kinds.append("estimator")
        out["kind"] = kind = self.pick(kinds)
        if kind == "estimator":
            self.limit(xv, rawv, x)
        several = isinstance(self.params.get("quantile_alpha"), list) or self.family == "multi" or self.targets > 1
        if not several and kind != "cv" and self.chance(0.15):
            info["base_margin"] = np.round(rng.normal(size=self.n) * 0.3, 3)
            infov["base_margin"] = np.round(rng.normal(size=len(yv)) * 0.3, 3)
        out.update(
            params=self.params, kinds=dict(zip(self.names, self.kinds)), layout=self.layout, targets=self.targets,
            x=raw, y=[number(v) for v in np.ravel(y)], info={k: v.tolist() for k, v in info.items()},
            xv=rawv, yv=[number(v) for v in np.ravel(yv)], infov={k: v.tolist() for k, v in infov.items()},
            rounds=int(rng.integers(1, 25)), stop=int(rng.integers(1, 5)) if self.chance(0.5) else None,
        )
        x, xv = self.arrange(x), self.arrange(xv)
        out["out"] = getattr(self, "record_" + kind)(x, y, info, xv, yv, infov)
        return out

    def record_train(self, x, y, info, xv, yv, infov):
        rng, out, p = self.rng, self.out, self.params
        dtrain = xgb.DMatrix(x, y, enable_categorical=True, **info)
        dvalid = xgb.DMatrix(xv, yv, enable_categorical=True, **infov)
        rounds, stop = out["rounds"], out["stop"]
        out["learningRates"] = [round(0.5 * 0.9**k, 3) for k in range(rounds)] if not self.linear and self.chance(0.2) else None
        out["saveBest"] = bool(stop and not self.linear and self.chance(0.4))
        out["minDelta"] = 0.001 if self.chance(0.3) else 0.0
        out["customMetric"] = self.chance(0.2)
        out["customObjective"] = self.objective == "reg:squarederror" and self.targets == 1 and self.chance(0.4)
        lines, results = [], {}
        callbacks = [xgb.callback.EvaluationMonitor(period=3, logger=lines.append)]
        if out["learningRates"]:
            callbacks.append(xgb.callback.LearningRateScheduler(out["learningRates"]))
        if stop:
            stopping = xgb.callback.EarlyStopping(rounds=stop, save_best=out["saveBest"], min_delta=out["minDelta"])
            callbacks.append(stopping)
        b = xgb.train(
            p, dtrain, rounds, evals=[(dtrain, "train"), (dvalid, "valid")], evals_result=results, callbacks=callbacks,
            verbose_eval=False,
            custom_metric=custom_metric if out["customMetric"] else None,
            obj=custom_objective if out["customObjective"] else None,
        )
        r = {
            "model": model(b), "history": history(results), "lines": [line.rstrip("\n") for line in lines],
            "value": tensor(b.predict(dvalid)), "margin": tensor(b.predict(dvalid, output_margin=True)),
            "contributions": tensor(b.predict(dvalid, pred_contribs=True)), "dump": b.get_dump(with_stats=True),
        }
        if self.linear:
            r["scores"] = {"weight": b.get_score(importance_type="weight")}
            return r
        r["leaf"] = tensor(b.predict(dvalid, pred_leaf=True))
        r["interactions"] = tensor(b.predict(dvalid, pred_interactions=True)) if self.n < 100 else None
        kinds = ("weight", "gain", "cover", "total_gain", "total_cover")
        r["scores"] = {t: b.get_score(importance_type=t) for t in kinds}
        if "multi_strategy" not in p:
            r["table"] = tree_table(b)
        if not out["saveBest"] and "num_parallel_tree" not in p and self.chance(0.4):
            # Fresh data that shares the categories of the model.
            categories = b.get_categories() if self.layout == "frame" else None
            types = None if categories is None or categories.empty() else categories
            more = xgb.DMatrix(xv, yv, enable_categorical=True, feature_types=types, **infov)
            r["continued"] = model(xgb.train({**p, "eta": 0.2}, more, 3, xgb_model=b))
        return r

    def record_cv(self, x, y, info, xv, yv, infov):
        out, rng = self.out, self.rng
        stratified = self.family in ("binary", "multi") and self.targets == 1 and self.chance(0.6)
        nfold = int(rng.integers(2, 12 if self.n > 30 else 4))
        if stratified and np.min(np.bincount(y)) < nfold:
            nfold = 2
        out.update(stratified=stratified, nfold=nfold, shuffle=self.chance(0.8), seed=int(rng.integers(0, 1000)))
        lines = []
        r = xgb.cv(
            self.params, xgb.DMatrix(x, y, enable_categorical=True, **info), out["rounds"], nfold=nfold,
            stratified=stratified, early_stopping_rounds=out["stop"], seed=out["seed"], shuffle=out["shuffle"],
            as_pandas=False, callbacks=[xgb.callback.EvaluationMonitor(period=2, show_stdv=True, logger=lines.append)],
        )
        return {"cv": {k: [number(v) for v in s] for k, s in r.items()}, "lines": [line.rstrip("\n") for line in lines]}

    def record_estimator(self, x, y, info, xv, yv, infov):
        out = self.out
        p = dict(self.params)
        for name in ("nthread", "num_class"):
            p.pop(name, None)
        names = {"eta": "learning_rate", "lambda": "reg_lambda", "alpha": "reg_alpha", "seed": "random_state"}
        p = {names.get(k, k): v for k, v in p.items()}
        p.update(n_estimators=out["rounds"], n_jobs=1)
        if out["stop"]:
            p["early_stopping_rounds"] = out["stop"]
        out["params"] = p
        ranking, classes = self.family == "rank", self.family in ("binary", "multi")
        m = (xgb.XGBRanker if ranking else xgb.XGBClassifier if classes else xgb.XGBRegressor)(**p)
        kw = {}
        if "weight" in info:
            size = len(np.unique(infov["qid"])) if ranking else len(yv)
            kw.update(sample_weight=info["weight"], sample_weight_eval_set=[info["weight"], np.ones(size)])
        if "base_margin" in info:
            margins = [info["base_margin"], infov["base_margin"]]
            kw.update(base_margin=margins[0], base_margin_eval_set=margins)
        if ranking:
            kw.update(qid=info["qid"], eval_qid=[info["qid"], infov["qid"]])
        m.fit(x, y, eval_set=[(x, y), (xv, yv)], verbose=False, **kw)
        r = {
            "model": model(m.get_booster(), config=False), "history": history(m.evals_result()),
            "value": tensor(m.predict(xv)), "intercept": tensor(m.intercept_),
        }
        if not self.linear:
            r["importances"], r["leaf"] = tensor(m.feature_importances_), tensor(m.apply(xv))
        else:
            r["coefficients"] = tensor(m.coef_)
        if classes:
            r["probabilities"] = tensor(m.predict_proba(xv))
        if ranking and self.layout == "frame":
            r["score"] = number(m.score(xv.assign(qid=infov["qid"]), yv))
        elif not ranking:
            r["score"] = number(m.score(xv, yv))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.json")
            m.save_model(path)
            with open(path, encoding="utf8") as f:
                r["file"] = f.read()
        return r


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
        try:
            out = Case(args.seed, index, args.max_rows).record()
        except Exception as e:
            out = {"id": f"{args.seed}/{index}", "skip": repr(e)[:300]}
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
