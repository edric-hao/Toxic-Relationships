#!/usr/bin/env python3
"""
Sensitivity of the D3 (peptide_tox) probe results to the negatives that carry the UniProt Toxin or Virulence keyword
(flagged by 23_captp_keyword_check.py --all-d3-negatives, exact keyword match). The official D3 split is NOT changed.
Per model (mean pooling), the probe layer is the one chosen by MM validation AUROC on the full data. Three conditions:
  full           all rows, as in the main results
  test_drop      flagged rows removed from the test split only
  train_test_drop  flagged rows removed from train and test (the probe is refit)
Only rows with label 0 can be flagged here. Reports MM and LR test AUROC. Needs the mean-pooled embeddings of D3.

    python scripts/25_d3_keyword_sensitivity.py --hits results/captp_check_d3/hits.csv \
        --models esm2_8m esm2_35m esm2_150m esm2_650m --out results/analysis/d3_keyword_sensitivity.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from plm_common import LRProbe, MMProbe, SPLITS, auroc, check_embeddings_match, load_pkl


def exact_flag(kw):
    return bool({"Toxin", "Virulence"} & set(str(kw).split(";"))) if isinstance(kw, str) else False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hits", default="results/captp_check_d3/hits.csv")
    p.add_argument("--models", nargs="+", default=["esm2_8m", "esm2_35m", "esm2_150m", "esm2_650m"])
    p.add_argument("--dataset", default="peptide_tox")
    p.add_argument("--data-dir", default="data/splits")
    p.add_argument("--emb-root", default="results/embeddings/pretrained")
    p.add_argument("--out", default="results/analysis/d3_keyword_sensitivity.json")
    a = p.parse_args()

    h = pd.read_csv(a.hits)
    flagged = set(h.loc[h["kw"].map(exact_flag), "id"].astype(str))
    dfs = {sp: pd.read_csv(os.path.join(a.data_dir, a.dataset, f"{sp}.csv")) for sp in SPLITS}
    n_flag = {sp: int(dfs[sp]["id"].astype(str).isin(flagged).sum()) for sp in SPLITS}
    for sp in SPLITS:
        bad = dfs[sp][dfs[sp]["id"].astype(str).isin(flagged)]
        assert (bad["label"] == 0).all(), "a flagged id is not a negative"
    print("flagged rows per split:", n_flag, "| flagged ids in hits:", len(flagged))

    out = {"flagged_per_split": n_flag, "models": {}}
    for m in a.models:
        d = os.path.join(a.emb_root, m, a.dataset)
        emb = {sp: load_pkl(os.path.join(d, f"{sp}_embeddings.pkl")) for sp in SPLITS}
        for sp in SPLITS:
            check_embeddings_match(emb[sp], dfs[sp], f"{a.dataset}/{sp}")
        X = {sp: emb[sp]["mean"] for sp in SPLITS}
        y = {sp: np.asarray(emb[sp]["labels"]).astype(int) for sp in SPLITS}
        keep = {sp: ~dfs[sp]["id"].astype(str).isin(flagged).to_numpy() for sp in SPLITS}

        # layer by MM validation AUROC on the full data
        best, best_v = 0, -1.0
        for L in range(X["train"].shape[1]):
            v = auroc(y["val"], MMProbe().fit(X["train"][:, L, :], y["train"]).score(X["val"][:, L, :]))
            if v > best_v:
                best, best_v = L, v

        def run(tr_mask, te_mask):
            tr, te = X["train"][tr_mask][:, best, :], X["test"][te_mask][:, best, :]
            ytr, yte = y["train"][tr_mask], y["test"][te_mask]
            mm, lr = MMProbe().fit(tr, ytr), LRProbe().fit(tr, ytr)
            return {"n_train": int(tr_mask.sum()), "n_test": int(te_mask.sum()),
                    "mm_auroc": float(auroc(yte, mm.score(te))), "lr_auroc": float(auroc(yte, lr.predict_proba(te)))}

        all_tr, all_te = np.ones(len(y["train"]), bool), np.ones(len(y["test"]), bool)
        out["models"][m] = {"layer": best,
                            "full": run(all_tr, all_te),
                            "test_drop": run(all_tr, keep["test"]),
                            "train_test_drop": run(keep["train"], keep["test"])}
        r = out["models"][m]
        print(f"{m} L{best}: " + " | ".join(f"{c} mm {r[c]['mm_auroc']:.3f} lr {r[c]['lr_auroc']:.3f}"
                                            for c in ("full", "test_drop", "train_test_drop")))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("->", a.out)


if __name__ == "__main__":
    main()
