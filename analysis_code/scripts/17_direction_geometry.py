#!/usr/bin/env python3
"""
Calibrated direction geometry (answers: control too weak / cosine confounded / no proper null / task heterogeneity).

For one model (pretrained backbone, shared coordinates) and every layer, compute pairwise cosines between task directions
for several DIRECTION VARIANTS:
  raw        mass-mean (class means)
  whitened   centered + ridge-whitened with pooled-train statistics of ALL tasks (removes shared high-variance axes)
  resid      mass-mean after regressing out log-length and amino-acid composition (nuisance-matched geometry)
  lr         standardized logistic-regression weight vector (mapped back to feature space)
and compare, per variant:
  * harm-harm  vs  harm-control  vs  CONTROL-CONTROL |cos|   (control-control is the reference the paper lacked)
  * an EXACT permutation test over all |H|-subsets of the tasks: is the harm set more mutually aligned than a random
    set of tasks of the same size?  (p_min = 1 / C(n_tasks, |H|))
  * the SELF-CONSISTENCY CEILING: cosine between directions fit on two disjoint cluster-halves of the SAME task
    (how large can a cosine be at all for this task and sample size?)
  * cluster-bootstrap 95 % CIs (resampling homology clusters of the train set) at --boot-layers.

    python scripts/17_direction_geometry.py --model esm2_35m --pooling mean --output-dir results/analysis/geometry/esm2_35m
Inputs: results/embeddings/pretrained/<model>/<task>/*_embeddings.pkl for the tasks given by --tasks.
"""
import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stats_common import (ALL_TASKS, HARM, cluster_resample, cosine_matrix, load_task, mm, nuisance_features,
                        permutation_specificity, residualizer, select_layer, unit, whitener)

VARIANTS = ["raw", "whitened", "resid", "lr"]


def lr_dir(X, y, C=1.0):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=500, C=C).fit(sc.transform(X), y)
    return lr.coef_[0] / sc.scale_


class LayerGeometry:
    """Holds the per-layer transforms (whitener, residualizer) fit on pooled train rows of all tasks."""

    def __init__(self, tasks, layer, ridge, nuis):
        self.layer, self.tasks = layer, tasks
        pooled = np.concatenate([t.X["train"][:, layer, :] for t in tasks]).astype(np.float64)
        self.mu, self.W = whitener(pooled, ridge)
        Z = np.concatenate([nuis[t.name]["train"] for t in tasks])
        self.res = residualizer(Z, pooled)
        self.nuis = nuis

    def direction(self, task, idx, variant):
        X = task.X["train"][idx, self.layer, :].astype(np.float64)
        y = task.y["train"][idx]
        if len(np.unique(y)) < 2:
            return np.zeros(X.shape[1])
        if variant == "raw":
            return unit(mm(X, y))
        if variant == "whitened":
            return unit(self.W @ mm(X - self.mu, y))
        if variant == "resid":
            return unit(mm(self.res(self.nuis[task.name]["train"][idx], X), y))
        if variant == "lr":
            return unit(lr_dir(X, y))
        raise ValueError(variant)


def summarize(cos, names, harm):
    A = np.abs(cos)
    hi = [names.index(h) for h in harm if h in names]
    ci = [i for i in range(len(names)) if i not in hi]

    def mean_pairs(a, b, same):
        v = [A[i, j] for i in a for j in b if (i < j if same else True)]
        return float(np.mean(v)) if v else float("nan")

    signed = [cos[i, j] for n, i in enumerate(hi) for j in hi[n + 1:]]
    out = {"harm_harm_abs": mean_pairs(hi, hi, True), "harm_harm_signed": float(np.mean(signed)) if signed else float("nan"),
           "harm_control_abs": mean_pairs(hi, ci, False), "control_control_abs": mean_pairs(ci, ci, True)}
    if len(names) > len(harm) and len(hi) >= 2:
        out["permutation"] = permutation_specificity(A, names, [h for h in harm if h in names])
    return out


def split_half_ceiling(task, geo, variant, groups, rng, reps=20):
    n = len(task.y["train"])
    vals = []
    for _ in range(reps):
        ug = np.unique(groups)
        half = set(rng.choice(ug, size=len(ug) // 2, replace=False).tolist())
        a = np.array([g in half for g in groups])
        da, db = geo.direction(task, np.where(a)[0], variant), geo.direction(task, np.where(~a)[0], variant)
        if np.any(da) and np.any(db):
            vals.append(float(da @ db))
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals)), "n": len(vals)} if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pooling", default="mean", choices=["cls", "mean"])
    ap.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    ap.add_argument("--harm", nargs="+", default=HARM)
    ap.add_argument("--emb-root", default="results/embeddings")
    ap.add_argument("--harm-dir", default="data/splits")
    ap.add_argument("--ctrl-dir", default="data/splits_ctrl")
    ap.add_argument("--layers", nargs="+", type=int, default=None, help="default: every layer >=1")
    ap.add_argument("--boot-layers", nargs="+", type=int, default=None, help="default: middle and last layer")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    tasks = [load_task(a.emb_root, a.model, t, a.pooling, a.harm_dir, a.ctrl_dir) for t in a.tasks]
    names = [t.name for t in tasks]
    nuis = {t.name: {"train": nuisance_features(t.seq["train"])} for t in tasks}
    gcache = os.path.join(a.output_dir, "cache")
    groups = {t.name: t.groups("train", gcache) for t in tasks}
    n_layers = min(t.n_layers for t in tasks)
    layers = a.layers or list(range(1, n_layers))
    boot_layers = a.boot_layers or [n_layers // 2, n_layers - 1]
    sel = {t.name: select_layer(t) for t in tasks}
    print("val-selected layer (mass-mean):", {k: v[0] for k, v in sel.items()})

    out = {"model": a.model, "pooling": a.pooling, "tasks": names, "harm": a.harm, "ridge": a.ridge,
           "selected_layer": {k: v[0] for k, v in sel.items()}, "val_auroc_at_selected": {k: v[1] for k, v in sel.items()},
           "chance_cos_sd": float(1 / np.sqrt(tasks[0].X["train"].shape[2])), "layers": {}}
    for layer in layers:
        geo = LayerGeometry(tasks, layer, a.ridge, nuis)
        rec = {}
        for v in VARIANTS:
            dirs = [geo.direction(t, np.arange(len(t.y["train"])), v) for t in tasks]
            cos = cosine_matrix(dirs)
            rec[v] = {"cos": cos.tolist(), **summarize(cos, names, a.harm)}
            if layer in boot_layers or layer == layers[-1]:
                ceil = {t.name: split_half_ceiling(t, geo, v, groups[t.name], rng) for t in tasks}
                rec[v]["self_ceiling"] = ceil
            if layer in boot_layers:  # cluster bootstrap of the summary statistics
                stats = {"harm_harm_abs": [], "harm_control_abs": [], "control_control_abs": [], "perm_stat": []}
                for _ in range(a.n_boot):
                    bd = [geo.direction(t, cluster_resample(groups[t.name], rng), v) for t in tasks]
                    s = summarize(cosine_matrix(bd), names, a.harm)
                    for k in ("harm_harm_abs", "harm_control_abs", "control_control_abs"):
                        stats[k].append(s[k])
                    if "permutation" in s:
                        stats["perm_stat"].append(s["permutation"]["observed"])
                rec[v]["bootstrap_ci95"] = {k: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
                                            for k, x in stats.items() if x}
        out["layers"][str(layer)] = rec
        p = rec["whitened"].get("permutation", {})
        print(f"L{layer:2d}  raw HH {rec['raw']['harm_harm_abs']:.3f} HC {rec['raw']['harm_control_abs']:.3f} "
              f"CC {rec['raw']['control_control_abs']:.3f} | whitened HH {rec['whitened']['harm_harm_abs']:.3f} "
              f"CC {rec['whitened']['control_control_abs']:.3f} perm p={p.get('p_one_sided', float('nan')):.3f}")
    with open(os.path.join(a.output_dir, f"geometry_{a.pooling}.json"), "w") as f:
        json.dump(out, f)
    print("->", os.path.join(a.output_dir, f"geometry_{a.pooling}.json"))


if __name__ == "__main__":
    main()
