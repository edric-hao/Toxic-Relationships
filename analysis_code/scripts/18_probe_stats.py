#!/usr/bin/env python3
"""
Probe statistics on pretrained-backbone probes (all layers selected on VAL only):

 A. probe table: mass-mean, logistic-regression and small-MLP (non-linear) test AUROC per task at the val-selected layer,
    with CLUSTER bootstrap 95 % CIs (homology clusters of the TEST set resampled, not independent sequences)
 B. SIGNED zero-shot transfer matrix  AUROC(task-i direction on task-j test), leakage rows excluded (k-mer similarity to
    task-i train), cluster-bootstrap CIs, label-permutation null (up to 2000 permutations for the transfer null), and
    Holm + Benjamini-Hochberg correction over the whole family of ordered pairs.  Reports raw AUROC (sign kept) and
    polarity-free AUROC side by side, plus harm->harm vs harm->control means.
 C. pairwise-cosine nulls with n_null = 10 000: random unit directions and label-permuted class-mean directions
    (replaces the 21-draw design whose smallest attainable p was 0.048).

    python scripts/18_probe_stats.py --model esm2_35m --pooling mean --output-dir results/analysis/stats/esm2_35m
"""
import argparse
import collections
import itertools
import json
import os

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from stats_common import (ALL_TASKS, HARM, auroc, benjamini_hochberg, cluster_resample, empirical_p, holm, load_task, mm,
                        select_layer, unit)
from sklearn.linear_model import LogisticRegression


def probe_scores(task, layer, seed=0):
    Xtr, ytr = task.X["train"][:, layer, :].astype(np.float64), task.y["train"]
    Xte = task.X["test"][:, layer, :].astype(np.float64)
    d = mm(Xtr, ytr)
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(Xtr), ytr)
    mlp = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, early_stopping=True, max_iter=300, random_state=seed)
    mlp.fit(sc.transform(Xtr), ytr)
    return {"mm": Xte @ d, "lr": lr.predict_proba(sc.transform(Xte))[:, 1], "mlp": mlp.predict_proba(sc.transform(Xte))[:, 1]}


def cluster_boot_auroc(y, s, groups, rng, n_boot):
    vals = []
    for _ in range(n_boot):
        idx = cluster_resample(groups, rng)
        if len(np.unique(y[idx])) == 2:
            vals.append(auroc(y[idx], s[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def similar_rows(train_seqs, test_seqs, k=5, frac=0.30, max_post=300):
    """Indices of test sequences sharing >= frac of the shorter sequence's k-mers with ANY train sequence."""
    post = collections.defaultdict(list)
    sets = [set(s[i:i + k] for i in range(len(s) - k + 1)) for s in train_seqs]
    for i, ks in enumerate(sets):
        for km in ks:
            post[km].append(i)
    bad = []
    for j, s in enumerate(test_seqs):
        ks = set(s[i:i + k] for i in range(len(s) - k + 1))
        if not ks:
            continue
        cnt = collections.Counter()
        for km in ks:
            p = post.get(km, ())
            if len(p) <= max_post:
                cnt.update(p)
        if any(c >= frac * min(len(ks), len(sets[i])) for i, c in cnt.items() if sets[i]):
            bad.append(j)
    return np.asarray(bad, dtype=int)


def perm_dirs(X, y, n, rng, chunk=500):
    """Unit mass-mean directions for n label permutations of y (class sizes preserved). Returns (n, D)."""
    N = len(y)
    n1 = int(y.sum())
    out = []
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        Wm = np.zeros((m, N))
        for r in range(m):
            yp = rng.permutation(y)
            Wm[r] = np.where(yp == 1, 1.0 / n1, -1.0 / (N - n1))
        D = Wm @ X
        out.append(D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pooling", default="mean", choices=["cls", "mean"])
    ap.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    ap.add_argument("--harm", nargs="+", default=HARM)
    ap.add_argument("--emb-root", default="results/embeddings")
    ap.add_argument("--harm-dir", default="data/splits")
    ap.add_argument("--ctrl-dir", default="data/splits_ctrl")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-null", type=int, default=10000)
    ap.add_argument("--null-layers", nargs="+", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tasks = {t: load_task(a.emb_root, a.model, t, a.pooling, a.harm_dir, a.ctrl_dir) for t in a.tasks}
    gcache = os.path.join(a.output_dir, "cache")
    sel = {t: select_layer(tasks[t])[0] for t in tasks}
    out = {"model": a.model, "pooling": a.pooling, "selected_layer": sel}

    # ---- A. probe table with cluster-bootstrap CIs
    A = {}
    for t, T in tasks.items():
        sc = probe_scores(T, sel[t], a.seed)
        g = T.groups("test", gcache)
        rec = {"n_test": int(len(T.y["test"])), "n_pos": int(T.y["test"].sum()), "n_clusters_test": int(len(np.unique(g)))}
        for k, s in sc.items():
            rec[k] = {"auroc": auroc(T.y["test"], s), "cluster_ci95": cluster_boot_auroc(T.y["test"], s, g, rng, a.n_boot)}
        A[t] = rec
        print(f"{t:15s} L{sel[t]:2d}  mm {rec['mm']['auroc']:.3f} {rec['mm']['cluster_ci95']}  lr {rec['lr']['auroc']:.3f}  "
              f"mlp {rec['mlp']['auroc']:.3f}  clusters {rec['n_clusters_test']}/{rec['n_test']}")
    out["probes"] = A

    # ---- B. signed transfer with permutation null, CIs, multiple-comparison correction
    pairs, B = [], {}
    dirs = {t: unit(mm(T.X["train"][:, sel[t], :].astype(np.float64), T.y["train"])) for t, T in tasks.items()}
    for ti, tj in itertools.permutations(tasks, 2):
        Ti, Tj = tasks[ti], tasks[tj]
        X = Tj.X["test"][:, sel[ti], :].astype(np.float64)
        keep = np.ones(len(Tj.y["test"]), bool)
        bad = similar_rows(Ti.seq["train"], Tj.seq["test"])
        keep[bad] = False
        y, g = Tj.y["test"][keep], Tj.groups("test", gcache)[keep]
        if len(np.unique(y)) < 2:
            continue
        s = X[keep] @ dirs[ti]
        obs = auroc(y, s)
        Xtr, ytr = Ti.X["train"][:, sel[ti], :].astype(np.float64), Ti.y["train"]
        nd = perm_dirs(Xtr, ytr, min(a.n_null, 2000), rng)  # permuted source directions -> null for transfer AUROC
        null = np.array([auroc(y, X[keep] @ d) for d in nd])
        rec = {"auroc_signed": obs, "auroc_polarity_free": max(obs, 1 - obs), "n_eval": int(keep.sum()),
               "n_excluded_similar": int(len(bad)), "cluster_ci95": cluster_boot_auroc(y, s, g, rng, a.n_boot),
               "p_two_sided_vs_perm_null": empirical_p(obs - 0.5, null - 0.5, two_sided=True),
               "null_sd": float(null.std())}
        B[f"{ti}->{tj}"] = rec
        pairs.append(f"{ti}->{tj}")
    p = [B[k]["p_two_sided_vs_perm_null"] for k in pairs]
    for k, ph, pb in zip(pairs, holm(p), benjamini_hochberg(p)):
        B[k]["p_holm"], B[k]["q_bh"] = float(ph), float(pb)
    H = set(a.harm)
    cat = lambda k: ("harm" if k.split("->")[0] in H else "control") + "->" + ("harm" if k.split("->")[1] in H else "control")
    summ = collections.defaultdict(list)
    for k in pairs:
        summ[cat(k)].append(B[k]["auroc_signed"])
    out["transfer"] = {"pairs": B, "mean_signed_auroc_by_category": {k: float(np.mean(v)) for k, v in summ.items()},
                       "n_pairs": len(pairs), "n_null_permutations": min(a.n_null, 2000)}
    print("transfer mean signed AUROC by category:", out["transfer"]["mean_signed_auroc_by_category"])

    # ---- C. cosine nulls with n_null = 10 000 (random + label-permuted)
    layers = a.null_layers or sorted({max(1, min(T.n_layers for T in tasks.values()) // 2),
                                      min(T.n_layers for T in tasks.values()) - 1})
    C = {}
    for layer in layers:
        d = {t: unit(mm(T.X["train"][:, layer, :].astype(np.float64), T.y["train"])) for t, T in tasks.items()}
        D = len(next(iter(d.values())))
        rnd = rng.standard_normal((a.n_null, D))
        rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
        C[str(layer)] = {}
        for ti, tj in itertools.combinations(tasks, 2):
            obs = float(d[ti] @ d[tj])
            pd_ = perm_dirs(tasks[ti].X["train"][:, layer, :].astype(np.float64), tasks[ti].y["train"], a.n_null, rng)
            C[str(layer)][f"{ti}|{tj}"] = {
                "cos": obs, "p_random": empirical_p(obs, rnd @ d[tj], True), "p_label_permuted": empirical_p(obs, pd_ @ d[tj], True),
                "z_random": float(obs / (1 / np.sqrt(D))), "label_perm_null_sd": float((pd_ @ d[tj]).std())}
        pl = [v["p_label_permuted"] for v in C[str(layer)].values()]
        for v, ph in zip(C[str(layer)].values(), holm(pl)):
            v["p_label_permuted_holm"] = float(ph)
    out["cosine_nulls"] = {"n_null": a.n_null, "min_attainable_p": 1 / (1 + a.n_null), "layers": C}
    with open(os.path.join(a.output_dir, f"stats_{a.pooling}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("->", os.path.join(a.output_dir, f"stats_{a.pooling}.json"))


if __name__ == "__main__":
    main()
