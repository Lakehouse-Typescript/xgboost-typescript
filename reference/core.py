"""Random training runs recorded with the real XGBoost.

Usage: python core.py SEED COUNT [--objectives a,b] [--start N] [--max-rows N] > cases.jsonl

Every line is one case: data, parameters and everything the library returned. The library aborts the
process in a few corner cases, `record.sh` continues behind them with `--start`.
"""

import argparse
import base64
import json
import sys

import numpy as np
import scipy.sparse as sp
import xgboost as xgb

REGRESSION = [
    "reg:squarederror", "reg:squaredlogerror", "reg:squaredlog1perror", "reg:logistic",
    "reg:pseudohubererror", "reg:absoluteerror", "reg:quantileerror", "reg:expectileerror",
    "reg:normal", "reg:gamma", "reg:tweedie", "count:poisson",
]
BINARY = ["binary:logistic", "binary:logitraw", "binary:hinge"]
MULTICLASS = ["multi:softmax", "multi:softprob"]
RANKING = ["rank:ndcg", "rank:map", "rank:pairwise"]
SURVIVAL = ["survival:aft", "survival:cox"]
OBJECTIVES = REGRESSION + BINARY + MULTICLASS + RANKING + SURVIVAL

METRICS = {
    "regression": ["rmse", "mae", "mape", "mphe"],
    "positive": ["rmsle", "poisson-nloglik", "gamma-nloglik", "gamma-deviance", "tweedie-nloglik@1.3", "rmse"],
    "binary": ["logloss", "error", "error@0.3", "auc", "aucpr", "rmse", "ams@0.1"],
    "multiclass": ["merror", "mlogloss", "auc", "aucpr"],
    "ranking": ["ndcg", "map", "pre", "ndcg@3", "map@5-", "pre@2", "ndcg-", "auc", "aucpr", "pre@2-"],
}


def encode(a):
    """Raw bytes of an array as base64 text."""
    return None if a is None else base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def decode(text, width):
    return np.frombuffer(base64.b64decode(text), np.float32).reshape(-1, width)


def first_line(e):
    lines = [line for line in str(e).split("\n") if line.strip()]
    return next((line for line in lines if "Check failed" in line), lines[0] if lines else "")[:300]


def decimal(rng, values):
    """One of the values or, when there are fractions, often any number between the smallest and the largest."""
    low, high = min(values), max(values)
    if not any(isinstance(v, float) for v in values) or rng.random() < 0.4:
        return values[int(rng.integers(len(values)))]
    v = float(f"{rng.uniform(low, high):.{[2, 3, 6, 17][int(rng.integers(4))]}g}")
    return v / 10 ** int(rng.integers(1, 7)) if low == 0 and rng.random() < 0.2 else v


class Case:
    """One random problem. All choices come from the generator of the case."""

    def __init__(self, seed, index, objectives, max_rows, min_rows=0, wide=False, extreme=False, few=False, linear=False):
        self.rng = np.random.default_rng([seed, index])
        self.id = f"{seed}/{index}"
        self.objective = self.pick(objectives)
        sizes = np.array([1, 3, 20, 100, 400, 1500, 9000])
        share = np.array([0.03, 0.07, 0.2, 0.3, 0.25, 0.13, 0.02]) * (sizes <= max_rows) * (sizes >= min_rows)
        self.rows = int(self.rng.choice(sizes, p=share / share.sum()))
        self.cols = int(self.rng.choice([1, 2, 3, 5, 9, 30], p=[0.19, 0.19, 0.2, 0.2, 0.19, 0.03]))
        self.wide = wide
        self.extreme = extreme
        self.few = few
        if wide:
            self.cols = self.pick([60, 200, 500])
        if few:
            self.cols = self.pick([5, 9, 24])
        self.linear = self.chance(0.35 if extreme else 0.1) or linear
        self.describe_data()
        self.choose_params()
        self.choose_metrics()

    def pick(self, values):
        return values[int(self.rng.integers(len(values)))]

    def chance(self, p):
        return self.rng.random() < p

    # ---------------------------------------------------------------- data

    def describe_data(self):
        objective, cols = self.objective, self.cols
        some = self.chance(0.3) and not self.linear
        self.categories = [self.pick([1, 2, 5, 20]) if some and self.chance(0.5) else 0 for _ in range(cols)]
        self.discrete = [self.pick([1, 2, 7]) if self.chance(0.3) else 0 for _ in range(cols)]
        self.missing = self.pick([0, 0, 0, 0.1, 0.5, 0.9])
        self.weights = self.rng.normal(size=cols)
        single = ("reg:quantileerror", "reg:expectileerror", "reg:normal")
        several = objective in REGRESSION + BINARY and objective not in single and self.chance(0.3)
        self.targets = self.pick([2, 3]) if several else 1
        self.classes = self.pick([2, 3, 5])
        self.alphas = None
        if objective in single[:2]:
            self.alphas = self.pick([[0.5], [0.1], [0.2, 0.8], [0.1, 0.5, 0.9]])
        self.outputs = self.targets
        if objective in MULTICLASS:
            self.outputs = self.classes
        elif self.alphas:
            self.outputs = len(self.alphas)
        elif objective == "reg:normal":
            self.outputs = 2
        self.vector_leaf = not self.linear and self.outputs > 1 and self.chance(0.4)
        self.max_relevance = self.pick([1, 4, 4])
        self.group_size = self.pick([3, 10, 60])
        self.soft_labels = self.chance(0.5)
        self.grouped = objective in RANKING or (self.outputs == 1 and self.chance(0.1))
        self.group_weights = objective in RANKING or self.chance(0.5)
        # The linear booster of the reference reads out of bounds with weights per group.
        self.weighted = self.chance(0.8 if self.few else 0.35) and not (self.linear and self.grouped and self.group_weights)
        # Few kinds of rows with weights of very different size and no regularization. Rounding wins splits there
        # that part nothing, and nodes have no rows.
        self.harsh = self.weighted and self.chance(0.5 if self.extreme or self.few else 0.2)
        self.margin = self.chance(0.15)
        self.sparse = self.chance(0.25)
        kinds = ["q", "q", "float", "int", "i"]
        self.types = ["c" if c else self.pick(kinds) for c in self.categories]
        names = self.rng.random()
        self.names = None
        if names < 0.15:
            self.names = [f"f name{i}" for i in range(cols)]
        elif names < 0.25:
            self.names = [f'é"{i}\\' for i in range(cols)]
        self.feature_weights = None
        if self.chance(0.15):
            self.feature_weights = (self.rng.random(cols) + 0.01).astype(np.float32)
        if self.wide:
            self.sparse, self.missing = True, self.pick([0.85, 0.95, 0.99])
            if self.feature_weights is not None:
                self.feature_weights[self.rng.random(cols) < 0.3] = 0

    def features(self, n):
        x = self.rng.normal(size=(n, self.cols)).astype(np.float32)
        for j in range(self.cols):
            levels = self.categories[j] or self.discrete[j]
            if levels:
                x[:, j] = np.floor(self.rng.random(n) * levels)
        if self.missing:
            x[self.rng.random(x.shape) < self.missing] = np.nan
        return x[self.rng.integers(0, min(n, 20), n)] if self.harsh else x

    def labels(self, x):
        """Targets on the scale the objective expects."""
        rng, objective, n = self.rng, self.objective, len(x)
        signal = np.nan_to_num(x) @ self.weights + rng.normal(size=n) * 0.3
        y = np.stack([signal * (1 + 0.3 * i) + rng.normal(size=n) * 0.2 + i for i in range(self.targets)], 1)
        if objective.startswith("reg:squaredlog"):
            return np.expm1(np.clip(y, -0.6, 4))
        if objective == "reg:logistic":
            return 1 / (1 + np.exp(-y)) if self.soft_labels else y > 0
        if objective == "reg:gamma":
            return np.exp(np.clip(y, -3, 3))
        if objective == "reg:tweedie":
            return np.maximum(0, y)
        if objective == "count:poisson":
            return np.floor(np.exp(np.clip(y, -3, 3)))
        if objective in BINARY:
            return y > 0
        if objective in MULTICLASS:
            return np.clip(np.floor((y - y.mean()) * 0.8 + self.classes / 2), 0, self.classes - 1)
        if objective in RANKING:
            return np.clip(np.floor(y * 0.8 + 1.5), 0, self.max_relevance)
        if objective == "survival:cox":
            return np.exp(np.clip(y, -3, 3)) * np.where(rng.random((n, 1)) < 0.3, -1, 1)
        return y

    def intervals(self, y):
        """Survival times with all kinds of censoring."""
        n, rng = len(y), self.rng
        time = np.exp(np.clip(y[:, 0], -3, 3))
        lower, upper = time * rng.uniform(0.5, 1, size=n), time * rng.uniform(1, 2, size=n)
        kind = rng.random(n)
        upper[kind < 0.2] = np.inf
        lower[(kind > 0.2) & (kind < 0.3)] = 0
        exact = (kind > 0.3) & (kind < 0.5)
        lower[exact] = upper[exact]
        return lower.astype(np.float32), upper.astype(np.float32)

    def dataset(self, n):
        rng = self.rng
        x = self.features(n)
        y = self.labels(x)
        d = {"x": x, "sparse": self.sparse}
        if self.objective == "survival:aft":
            d["lower"], d["upper"] = self.intervals(y)
        else:
            d["y"] = y.astype(np.float32)
        if self.grouped:
            count = int(rng.integers(0, max(1, n // self.group_size) + 1))
            cuts = np.sort(rng.integers(0, n + 1, size=count))
            d["group"] = np.diff(np.concatenate([[0], cuts, [n]])).astype(np.uint32)
        if self.weighted:
            size = len(d["group"]) if self.grouped and self.group_weights else n
            w = (rng.random(size) * 3).astype(np.float32)
            if self.chance(0.3):
                w[rng.random(size) < 0.2] = 0
            if self.harsh:
                w = (w * 10 ** rng.uniform(-9, 2, size)).astype(np.float32)
            w[0] = 1
            d["weight"] = w
        if self.margin:
            size = (n, self.outputs)
            margin = rng.normal(size=size) * (10 ** rng.uniform(-2, 38, size) if self.extreme else 0.5)
            d["margin"] = margin.astype(np.float32)
            if self.extreme and self.chance(0.5):
                d["margin"][rng.random(size) < 0.02] = self.pick([np.nan, np.inf, -np.inf])
        return d

    def matrix(self, d, feature_weights=None):
        x = d["x"]
        if d["sparse"]:
            row, col = np.nonzero(~np.isnan(x))
            indptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=len(x)))])
            x = sp.csr_matrix((x[row, col], col, indptr), shape=x.shape)
        out = xgb.DMatrix(
            x, d.get("y"), feature_types=self.types, feature_names=self.names, enable_categorical=True, nthread=1
        )
        if "group" in d:
            out.set_group(d["group"])
        if "weight" in d:
            out.set_weight(d["weight"])
        if "margin" in d:
            out.set_base_margin(d["margin"])
        if "lower" in d:
            out.set_float_info("label_lower_bound", d["lower"])
            out.set_float_info("label_upper_bound", d["upper"])
        if feature_weights is not None:
            out.set_info(feature_weights=feature_weights)
        return out

    @staticmethod
    def write(d):
        out = {k: encode(v) for k, v in d.items() if k not in ("group", "sparse")}
        out.update(rows=len(d["x"]), cols=d["x"].shape[1], sparse=d["sparse"])
        out["targets"] = d["y"].shape[1] if "y" in d else 0
        out["group"] = [int(v) for v in d["group"]] if "group" in d else None
        return out

    # ---------------------------------------------------------------- parameters

    def maybe(self, name, values, p=0.25):
        if self.chance(p):
            self.params[name] = decimal(self.rng, values)

    def choose_params(self):
        objective = self.objective
        self.params = {"objective": objective, "nthread": 1}
        p = self.params
        self.maybe("seed", list(range(1000)), 0.6)
        if self.linear:
            self.choose_linear()
        else:
            self.choose_trees()
            if self.few:
                self.keep_few_histograms()
        if self.alphas:
            name = "quantile_alpha" if "quantile" in objective else "expectile_alpha"
            p[name] = self.alphas if len(self.alphas) > 1 else self.alphas[0]
        if objective in MULTICLASS:
            p["num_class"] = self.classes
        if self.vector_leaf:
            p["multi_strategy"] = "multi_output_tree"
        self.maybe("seed_per_iteration", [1], 0.1)
        if objective not in ("rank:ndcg", "survival:cox"):
            self.maybe("base_score", [0.3, 0.7], 0.1)
        if objective in ("binary:logistic", "reg:logistic", "binary:logitraw"):
            self.maybe("scale_pos_weight", [0.5, 3.0], 0.3)
        if objective == "reg:pseudohubererror":
            self.maybe("huber_slope", [0.5, 2.0], 0.5)
        if objective == "reg:tweedie":
            self.maybe("tweedie_variance_power", [1.1, 1.9], 0.5)
        if objective == "count:poisson":
            self.maybe("max_delta_step", [0.1, 1.0], 0.5)
        if objective == "survival:aft":
            self.maybe("aft_loss_distribution", ["normal", "logistic", "extreme"], 0.8)
            self.maybe("aft_loss_distribution_scale", [0.5, 1.7], 0.5)
        if objective in RANKING:
            self.maybe("lambdarank_pair_method", ["mean", "topk"], 0.6)
            self.maybe("lambdarank_num_pair_per_sample", [1, 3, 8], 0.5)
            self.maybe("lambdarank_unbiased", [1], 0.3)
            self.maybe("lambdarank_normalization", [0], 0.2)
            self.maybe("lambdarank_score_normalization", [0], 0.2)
            self.maybe("lambdarank_bias_norm", [1.0, 2.0, 0.5], 0.2)
            self.maybe("ndcg_exp_gain", [0], 0.2)

    def choose_eta(self, usual, large, p=0.25):
        """Steps so large that models leave the range of numbers belong to extreme cases."""
        self.maybe("eta", large if self.extreme else usual, 0.6 if self.extreme else p)

    def choose_linear(self):
        p = self.params
        p["booster"] = "gblinear"
        p["updater"] = self.pick(["shotgun", "coord_descent"])
        selectors = ["cyclic", "shuffle"]
        if p["updater"] == "coord_descent":
            selectors += ["random", "greedy", "thrifty"]
            self.maybe("top_k", [1, 2], 0.3)
        p["feature_selector"] = self.pick(selectors)
        self.choose_eta([0.1, 1.0], [1.0, 5.0, 100.0], 0.3)
        self.maybe("lambda", [0.0, 0.01, 1.0, 3.0], 0.3)
        self.maybe("alpha", [0.0, 0.01, 0.3, 1.5], 0.3)
        self.maybe("tolerance", [0.01], 0.3)

    def choose_trees(self):
        p, vector, categorical = self.params, self.vector_leaf, any(self.categories)
        method = "hist" if vector else self.pick(["hist", "hist", "hist", "approx", "exact", "auto"])
        if method == "exact" and categorical:
            method = "approx"
        if method != "auto" or self.chance(0.5):
            p["tree_method"] = method
        self.maybe("max_depth", [1, 2, 3, 8])
        self.choose_eta([0.01, 0.1, 1.0], [1.0, 10.0, 1000.0, 1e10])
        self.maybe("gamma", [0.0, 0.1, 1.0, 4.0])
        self.maybe("min_child_weight", [0, 0.1, 3.0])
        self.maybe("lambda", [0.0, 0.1, 5.0])
        self.maybe("subsample", [0.1, 0.5, 0.9])
        self.maybe("colsample_bytree", [0.2, 0.5, 0.8])
        self.maybe("colsample_bylevel", [0.2, 0.5, 0.8], 0.15)
        self.maybe("num_parallel_tree", [2, 3], 0.15)
        if not vector:
            self.maybe("alpha", [0.0, 0.1, 1.0, 3.0])
            self.maybe("max_delta_step", [0.1, 0.7, 2.0], 0.15)
        if method == "exact":
            self.maybe("default_direction", ["left", "right"], 0.3)
            self.maybe("opt_dense_col", [0.0, 0.5], 0.3)
        else:
            self.maybe("max_bin", [2, 3, 16, 64, 512])
            self.maybe("colsample_bynode", [0.3, 0.7], 0.15)
            self.maybe("max_leaves", [2, 5, 20], 0.2)
            self.maybe("grow_policy", ["lossguide"], 0.2)
            if "grow_policy" in p and "max_leaves" in p and self.chance(0.5):
                p["max_depth"] = 0
            if categorical:
                self.maybe("max_cat_to_onehot", [1, 4, 30], 0.7)
                self.maybe("max_cat_threshold", [1, 2, 16])
            if method in ("hist", "auto") and "subsample" in p:
                self.maybe("sampling_method", ["gradient_based"], 0.3)
        if self.chance(0.2):
            signs = [0 if t == "c" else int(self.rng.integers(-1, 2)) for t in self.types]
            p["monotone_constraints"] = "(" + ",".join(map(str, signs)) + (",)" if len(signs) == 1 else ")")
        if self.cols > 2 and self.chance(0.2):
            def group():
                size = int(self.rng.integers(1, self.cols))
                return [int(v) for v in self.rng.choice(self.cols, size=size, replace=False)]

            p["interaction_constraints"] = json.dumps([group() for _ in range(int(self.rng.integers(1, 4)))])
        if self.harsh:
            p.update({"lambda": 0, "min_child_weight": 0, "eta": 1, "max_depth": 12})
        if vector:
            self.maybe("multi_projection_ratio", [0.3, 0.6], 0.2)
        if self.chance(0.25):
            self.maybe("booster", ["dart"], 0.5)
            p["rate_drop"] = decimal(self.rng, [0.1, 0.5, 1.0])
            self.maybe("one_drop", [1], 0.3)
            self.maybe("skip_drop", [0.1, 0.3], 0.3)
            self.maybe("sample_type", ["weighted"], 0.4)
            self.maybe("normalize_type", ["forest"], 0.4)

    def keep_few_histograms(self):
        """Deep trees whose histograms do not all stay in memory. Those left out are built again from the rows."""
        p = self.params
        p["max_cached_hist_node"] = self.pick([1, 2, 3, 5, 7, 11, 15, 31, 40])
        if p.get("max_depth", 6) < 6 and self.chance(0.7):
            p["max_depth"] = self.pick([7, 9, 12])
        if self.chance(0.5):
            p.update({"lambda": 0, "min_child_weight": 0})

    def choose_metrics(self):
        objective, p = self.objective, self.params
        scaled = "aft_loss_distribution_scale" in p
        self.metrics = []
        # The default `aft-nloglik` of the reference works with a scale of 1.
        if not (scaled or self.chance(0.6)):
            return
        if objective == "reg:normal":
            pool = ["normal-nloglik"]
        elif objective == "survival:aft":
            pool = ["aft-nloglik"] + ([] if scaled else ["interval-regression-accuracy"])
        elif objective == "survival:cox":
            pool = ["cox-nloglik"]
        elif self.alphas:
            pool = ["mae", "rmse", "quantile" if "quantile" in objective else "expectile"]
        elif objective in ("reg:gamma", "reg:tweedie", "count:poisson"):
            pool = METRICS["positive"]
        elif objective == "reg:logistic" or objective in BINARY:
            pool = [m for m in METRICS["binary"] if self.targets == 1 or "ams" not in m]
        elif objective in MULTICLASS:
            pool = METRICS["multiclass"]
        elif objective in RANKING:
            pool = METRICS["ranking"]
        else:
            pool = METRICS["regression"]
        self.metrics = [self.pick(pool) for _ in range(int(self.rng.integers(1, 4)))]

    def finish_choices(self):
        """Choices that depend on several of the above."""
        binary_only = ("map", "pre", "aucpr")
        if self.objective == "rank:map" or any(m.startswith(binary_only) for m in self.metrics):
            self.max_relevance = 1

    # ---------------------------------------------------------------- run

    def round_changes(self, rounds):
        """Custom gradients and parameter changes for a loop driven by the caller."""
        changes = []
        for i in range(rounds if self.chance(0.25) else 0):
            change = {}
            if i and not self.linear and "aft_loss_distribution_scale" not in self.params and self.chance(0.4):
                options = [
                    ("eta", decimal(self.rng, [0.05, 0.6])), ("lambda", decimal(self.rng, [0, 2.0])),
                    ("subsample", decimal(self.rng, [0.6, 1.0])), ("gamma", decimal(self.rng, [0, 1.5])),
                    ("max_depth", self.pick([2, 4])), ("max_bin", self.pick([8, 256])),
                    ("num_parallel_tree", self.pick([1, 2])), ("colsample_bylevel", 0.5), ("rate_drop", self.pick([0, 0.4])),
                    ("tree_method", "hist" if self.vector_leaf else self.pick(["hist", "approx"])),
                    ("seed", self.pick([1, 2])), ("grow_policy", self.pick(["lossguide", "depthwise"])),
                ]
                chosen = self.rng.choice(len(options), size=int(self.rng.integers(1, 3)), replace=False)
                change["params"] = [[options[j][0], str(options[j][1])] for j in chosen]
            if self.chance(0.4):
                shape = (self.rows, self.outputs)
                change["grad"] = encode(self.rng.normal(size=shape).astype(np.float32))
                hess = np.abs(self.rng.normal(size=shape)).astype(np.float32)
                change["hess"] = encode(np.ones_like(hess) if self.chance(0.3) else hess)
            changes.append(change)
        return changes

    def record(self):
        self.finish_choices()
        rounds = int(self.rng.integers(1, 6))
        train, test = self.dataset(self.rows), self.dataset(int(self.rng.integers(1, 60)))
        params = [[k, str(v)] for k, v in self.params.items()] + [["eval_metric", m] for m in self.metrics]
        out = {
            "id": self.id, "types": self.types, "names": self.names, "featureWeights": encode(self.feature_weights),
            "params": params, "rounds": rounds, "train": self.write(train), "test": self.write(test),
        }
        try:
            dtrain, dtest = self.matrix(train, self.feature_weights), self.matrix(test)
            booster = xgb.Booster([tuple(p) for p in params], [dtrain, dtest])
            changes = out["changes"] = self.round_changes(rounds)
            out["evals"] = []
            for i in range(rounds):
                change = changes[i] if changes else {}
                if "params" in change:
                    booster.set_param([tuple(p) for p in change["params"]])
                if "grad" in change:
                    grad, hess = (decode(change[k], self.outputs) for k in ("grad", "hess"))
                    booster.boost(dtrain, i, grad=grad, hess=hess)
                else:
                    booster.update(dtrain, i)
                out["evals"].append(booster.eval_set([(dtrain, "train"), (dtest, "test")], i))
            self.record_model(out, booster, dtrain, dtest, rounds)
        except Exception as e:  # The comparison expects an error for the same input.
            out["error"] = first_line(e)
        return out

    def record_model(self, out, booster, dtrain, dtest, rounds):
        def attempt(key, run):
            try:
                out[key] = run()
            except Exception as e:
                out[key] = {"error": first_line(e)}

        def tensor(p):
            return {"shape": list(p.shape), "data": encode(p)}

        def text(b):
            return bytes(b.save_raw("json")).decode()

        out["json"] = text(booster)
        out["ubj"] = encode(np.frombuffer(bytes(booster.save_raw("ubj")), np.uint8))
        # Some decimals of parameters change when the library reads what it has written.
        try:
            loaded = text(xgb.Booster(model_file=booster.save_raw("ubj")))
            if loaded != out["json"]:
                out["loaded"] = loaded
        except Exception:
            pass
        out["config"] = booster.save_config()
        out["predictions"] = {}
        out["value"] = tensor(booster.predict(dtest))
        out["margin"] = tensor(booster.predict(dtest, output_margin=True))
        out["valueOnTrain"] = tensor(booster.predict(dtrain))
        out["strictShape"] = list(booster.predict(dtest, strict_shape=True).shape)
        attempt("contributions", lambda: tensor(booster.predict(dtest, pred_contribs=True)))
        attempt("approximate", lambda: tensor(booster.predict(dtest, pred_contribs=True, approx_contribs=True)))
        if dtest.num_row() < 20:
            attempt("interactions", lambda: tensor(booster.predict(dtest, pred_interactions=True)))
        out["dumps"], out["scores"] = {}, {}
        for fmt in ("text", "json", "dot"):
            for stats in (False, True):
                try:
                    dump = booster.get_dump(with_stats=stats, dump_format=fmt)
                except Exception as e:
                    dump = {"error": first_line(e)}
                out["dumps"][f"{fmt} {'with' if stats else 'without'} stats"] = dump
        for kind in ("weight", "gain", "cover", "total_gain", "total_cover"):
            try:
                out["scores"][kind] = booster.get_score(importance_type=kind)
            except Exception as e:
                out["scores"][kind] = {"error": first_line(e)}
        if self.linear:
            return
        out["leaf"] = tensor(booster.predict(dtest, pred_leaf=True))
        begin = int(self.rng.integers(0, rounds))
        end = int(self.rng.integers(begin + 1, rounds + 1))
        out["range"] = [begin, end]
        out["valueInRange"] = tensor(booster.predict(dtest, iteration_range=(begin, end)))
        out["slice"] = text(booster[begin:end])
        if any("grad" in c for c in out["changes"]):
            return

        def go_on():
            more = booster.copy()
            more.update(dtrain, rounds)
            return text(more)

        attempt("continued", go_on)
        self.record_refresh(out, booster, dtrain, rounds)

    def record_refresh(self, out, booster, dtrain, rounds):
        """Updates the statistics of all trees with `process_type=update`."""
        if "rate_drop" in self.params:
            return
        leaf = int(self.rng.integers(0, 2))
        params = [p for p in out["params"] if p[0] != "tree_method"]
        params += [["process_type", "update"], ["updater", "refresh"], ["refresh_leaf", str(leaf)]]
        try:
            model = xgb.Booster([tuple(p) for p in params], [dtrain], model_file=booster.save_raw("ubj"))
            for i in range(rounds):
                model.update(dtrain, i)
            out["refresh"] = {"params": params, "json": bytes(model.save_raw("json")).decode()}
        except Exception:
            pass


def main(case=Case):
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--objectives", default=",".join(OBJECTIVES))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=9000)
    parser.add_argument("--min-rows", type=int, default=0)
    parser.add_argument("--wide", action="store_true", help="many columns with few values")
    parser.add_argument("--extreme", action="store_true", help="models that leave the range of numbers")
    parser.add_argument("--few-histograms", action="store_true", help="deep trees with a small max_cached_hist_node")
    parser.add_argument("--linear", action="store_true", help="linear models only")
    args = parser.parse_args()
    xgb.set_config(verbosity=0)
    for index in range(args.start, args.count):
        print("CASE", index, file=sys.stderr, flush=True)
        size = (args.max_rows, args.min_rows)
        kind = (args.wide, args.extreme, args.few_histograms, args.linear)
        recorded = case(args.seed, index, args.objectives.split(","), *size, *kind)
        print(json.dumps(recorded.record()), flush=True)


if __name__ == "__main__":
    main()
