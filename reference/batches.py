"""Random training runs on data in batches, recorded with the `QuantileDMatrix` and `DataIter` of XGBoost.

Usage: python batches.py SEED COUNT [options of core.py] > cases.jsonl

The problems are those of `core.py` for the `hist` tree method. The data for validation is made in one of these ways:

ref    in batches with the bins of the training data
exact  as a `DMatrix`, whose scores this package has to reach with the bins of the training data
own    in batches with bins of its own
plain  as a `DMatrix`
"""

import numpy as np
import scipy.sparse as sp
import xgboost as xgb

import core


class Batches(xgb.DataIter):
    def __init__(self, parts):
        super().__init__()
        self.parts, self.at = parts, 0

    def next(self, input_data):
        if self.at == len(self.parts):
            return False
        input_data(**self.parts[self.at])
        self.at += 1
        return True

    def reset(self):
        self.at = 0


class Case(core.Case):
    def __init__(self, *args):
        super().__init__(*args)
        # The first matrix is the training data, the second one is for validation.
        self.made = []
        self.validation = self.pick(["ref", "exact", "own", "plain"])

    def choose_params(self):
        self.linear = False
        # With query groups the package takes their weights and not those of rows.
        self.group_weights = True
        super().choose_params()

    def choose_trees(self):
        super().choose_trees()
        p = self.params
        p.pop("default_direction", None)
        p.pop("opt_dense_col", None)
        if p.get("tree_method") != "hist" or self.chance(0.5):
            p["tree_method"] = "hist"
        if "max_bin" not in p:
            self.maybe("max_bin", [2, 5, 100, 300], 0.4)

    def round_changes(self, rounds):
        changes = super().round_changes(rounds)
        for change in changes:
            kept = [p for p in change.get("params", []) if p[0] not in ("max_bin", "tree_method")]
            change.pop("params", None)
            if kept:
                change["params"] = kept
        return changes

    def split(self, d):
        """First rows of the batches and, with query groups, their first groups. No batch is empty."""
        n = len(d["x"])
        if "group" not in d:
            cuts = np.unique(self.rng.integers(0, n + 1, size=int(self.rng.integers(0, 6))))
            return [0, *[int(c) for c in cuts if 0 < c < n], n], None
        ends = np.concatenate([[0], np.cumsum(d["group"])])
        rows, groups = [0], [0]
        for g in np.unique(self.rng.integers(0, len(ends), size=int(self.rng.integers(0, 6)))):
            if rows[-1] < ends[g] < n:
                rows.append(int(ends[g]))
                groups.append(int(g))
        return [*rows, n], [*groups, len(ends) - 1]

    def dataset(self, n):
        d = super().dataset(n)
        if "group" in d and len(d["group"]) < n and self.chance(0.2):
            self.add_empty_groups(d, n)
        if self.made and self.validation == "ref":
            self.stay_inside(self.made[0], d["x"])
        d["batches"], d["batchGroups"] = self.split(d)
        self.made.append(d)
        return d

    def add_empty_groups(self, d, n):
        """As many groups as rows, where weights of groups are easily taken for those of rows."""
        size = int(self.pick([n, len(d["group"]) + 2]))
        at = np.sort(self.rng.permutation(size)[: len(d["group"])])
        for key in ("group", "weight"):
            if key in d:
                own = d[key]
                d[key] = np.zeros(size, own.dtype) if key == "group" else self.rng.random(size).astype(own.dtype)
                d[key][at] = own

    def stay_inside(self, train, x):
        """Removes values above the last bin. The library puts them into it, on the wrong side of its boundary."""
        used = np.full(len(train["x"]), True)
        if "weight" in train:
            used = train["weight"] > 0
            if "group" in train:
                used = np.repeat(used, train["group"])
        for j, levels in enumerate(self.categories):
            column, own = train["x"][used, j], x[:, j]
            most = 0 if np.isnan(column).all() else np.nanmax(column)
            own[own > most if levels else own >= np.float32(most + (abs(most) + np.float32(1e-5)))] = np.nan

    def matrix(self, d, feature_weights=None):
        first = d is self.made[0]
        if not first and self.validation in ("exact", "plain"):
            return super().matrix(d, feature_weights)
        parts = []
        for i, (b, e) in enumerate(zip(d["batches"], d["batches"][1:])):
            x = d["x"][b:e]
            if d["sparse"]:
                row, col = np.nonzero(~np.isnan(x))
                indptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=len(x)))])
                x = sp.csr_matrix((x[row, col], col, indptr), shape=x.shape)
            part = {"data": x, "feature_names": self.names, "feature_types": self.types}
            rows = {"label": "y", "base_margin": "margin", "label_lower_bound": "lower", "label_upper_bound": "upper"}
            part.update({to: d[key][b:e] for to, key in rows.items() if key in d})
            if "group" in d:
                g, h = d["batchGroups"][i : i + 2]
                part["group"] = d["group"][g:h]
                if "weight" in d and len(d["weight"]) == len(d["group"]):
                    b, e = g, h
            if "weight" in d:
                part["weight"] = d["weight"][b:e]
            if feature_weights is not None:
                part["feature_weights"] = feature_weights
            parts.append(part)
        ref = self.first if not first and self.validation == "ref" else None
        max_bin = int(self.params.get("max_bin", 256))
        out = xgb.QuantileDMatrix(Batches(parts), max_bin=max_bin, ref=ref, enable_categorical=True, nthread=1)
        if first:
            self.first = out
        return out

    def write(self, d):
        rest = {k: v for k, v in d.items() if k not in ("batches", "batchGroups")}
        return {**super().write(rest), "batches": d["batches"], "batchGroups": d["batchGroups"]}

    def record(self):
        return {**super().record(), "kind": "batches", "validation": self.validation}


if __name__ == "__main__":
    core.main(Case)
