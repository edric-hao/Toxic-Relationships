#!/usr/bin/env python3
"""
Identity-STRATIFIED shortcut baselines next to the PLM probe (answers: baselines are not stratified by identity; D3 leakage).

Every test sequence gets a novelty score = max over train sequences of the shared-5-mer fraction (of the shorter sequence);
bins: low (<0.10)  mid (0.10-0.30)  high (>=0.30, i.e. flagged homologous).  For each task and bin we report the test AUROC of
 * length, composition, first-30, dipeptide baselines (trained on TRAIN, C on VAL, as in 11_shortcut_baselines.py)
 * optionally the PLM mass-mean probe (--emb-root / --model), layer chosen on VAL
and cluster-bootstrap CIs (test clusters).  This answers: does the PLM beat composition/dipeptide where there is no homology?

    python scripts/19_baselines.py --tasks pft virulence peptide_tox peptide_tox_hom c_secreted ... \
        --model esm2_35m --pooling mean --output results/analysis/baselines_esm2_35m.json
"""
import argparse
import collections
import json
import os

import numpy as np
import pandas as pd

import importlib.util
_spec = importlib.util.spec_from_file_location("sb", os.path.join(os.path.dirname(os.path.abspath(__file__)), "11_shortcut_baselines.py"))
SB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SB)

from stats_common import ALL_TASKS, auroc, cluster_resample, csv_dir, kmer_groups, load_task, mm, select_layer

BINS = [("low", 0.0, 0.10), ("mid", 0.10, 0.30), ("high", 0.30, 1.01)]


def novelty(train_seqs, test_seqs, k=5, max_post=300):
    post = collections.defaultdict(list)
    sets = [set(s[i:i + k] for i in range(len(s) - k + 1)) for s in train_seqs]
    for i, ks in enumerate(sets):
        for km in ks:
            post[km].append(i)
    out = np.zeros(len(test_seqs))
    for j, s in enumerate(test_seqs):
        ks = set(s[i:i + k] for i in range(len(s) - k + 1))
        if not ks:
            continue
        cnt = collections.Counter()
        for km in ks:
            p = post.get(km, ())
            if len(p) <= max_post:
                cnt.update(p)
        out[j] = max([c / min(len(ks), len(sets[i])) for i, c in cnt.items() if sets[i]] or [0.0])
    return out


def boot(y, s, groups, rng, n=500):
    v = []
    for _ in range(n):
        i = cluster_resample(groups, rng)
        if len(np.unique(y[i])) == 2:
            v.append(auroc(y[i], s[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 20 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    ap.add_argument("--harm-dir", default="data/splits")
    ap.add_argument("--ctrl-dir", default="data/splits_ctrl")
    ap.add_argument("--emb-root", default="results/embeddings")
    ap.add_argument("--model", default=None, help="add the PLM probe (needs embeddings)")
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--min-class", type=int, default=8, help="skip bins with fewer examples of a class")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for t in a.tasks:
        d = csv_dir(t, a.harm_dir, a.ctrl_dir)
        tr, va, te = (pd.read_csv(os.path.join(d, t, f"{s}.csv")) for s in ("train", "val", "test"))
        ytr, yva, yte = (x["label"].astype(int).to_numpy() for x in (tr, va, te))
        nov = novelty(tr["sequence"].tolist(), te["sequence"].tolist())
        g = np.asarray(kmer_groups(te["sequence"].tolist()))
        scores = {}
        for mode in ["length", "composition", "first30", "dipeptide"]:
            Xtr, Xva, Xte = SB.features(mode, tr["sequence"].tolist(), va["sequence"].tolist(), te["sequence"].tolist())
            scores[mode], _ = SB.fit_predict(mode, Xtr, ytr, Xva, yva, Xte)
        if a.model:
            T = load_task(a.emb_root, a.model, t, a.pooling, a.harm_dir, a.ctrl_dir)
            L, _ = select_layer(T)
            scores["plm_mm"] = T.X["test"][:, L, :].astype(np.float64) @ mm(T.X["train"][:, L, :].astype(np.float64), T.y["train"])
        rec = {"n_test": len(te), "frac_flagged_homologous": float((nov >= 0.30).mean()), "bins": {}}
        for name, lo, hi in BINS + [("all", -1, 2)]:
            m = (nov >= lo) & (nov < hi)
            y = yte[m]
            if min((y == 1).sum(), (y == 0).sum()) < a.min_class:
                rec["bins"][name] = {"n": int(m.sum()), "note": "too few examples of one class"}
                continue
            rec["bins"][name] = {"n": int(m.sum()), "n_pos": int(y.sum()),
                                 **{k: {"auroc": auroc(y, s[m]), "cluster_ci95": boot(y, s[m], g[m], rng)} for k, s in scores.items()}}
        res[t] = rec
        low = rec["bins"].get("low", {})
        print(f"{t:16s} flagged {rec['frac_flagged_homologous']:.2f} | low-identity bin n={low.get('n')}: " +
              "  ".join(f"{k} {v['auroc']:.3f}" for k, v in low.items() if isinstance(v, dict) and "auroc" in v))
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    json.dump(res, open(a.output, "w"), indent=1)


if __name__ == "__main__":
    main()
