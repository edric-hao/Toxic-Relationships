#!/usr/bin/env python3
"""
Remove D4 positives that carry a UniProt Toxin (KW-0800) or Virulence (KW-0843) keyword.

Input : data/d4_cleaning/flagged_positives.csv  (id, split, ...), the 86 flagged positives
Action: drops those ids from data/splits/signal_peptide/{train,val,test}.csv. Split membership of every other row is unchanged.
Output: data/d4_cleaning/report.json, rewritten split files. Idempotent (a second run removes nothing).
"""
import argparse, json, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data/splits/signal_peptide")
ap.add_argument("--flagged", default="data/d4_cleaning/flagged_positives.csv")
ap.add_argument("--report", default="data/d4_cleaning/report.json")
a = ap.parse_args()
flag = pd.read_csv(a.flagged)
ids = set(flag["id"].astype(str))
rep, removed = {}, 0
for sp in ("train", "val", "test"):
    p = os.path.join(a.data_dir, f"{sp}.csv")
    df = pd.read_csv(p)
    hit = df["id"].astype(str).isin(ids)
    assert (df.loc[hit, "label"] == 1).all(), "a flagged id is not a positive"
    out = df[~hit]
    out.to_csv(p, index=False)
    removed += int(hit.sum())
    rep[sp] = {"removed": int(hit.sum()), "n": len(out), "pos": int(out["label"].sum()), "neg": int((out["label"] == 0).sum())}
rep["total_removed"] = removed
os.makedirs(os.path.dirname(a.report), exist_ok=True)
json.dump(rep, open(a.report, "w"), indent=2)
print(json.dumps(rep))
