#!/usr/bin/env python3
"""
Homology-aware re-split of D3 (peptide toxicity).  The official CAPTP split is homologous by construction (58 % of test rows
share a cluster with train/val).  Here train+val+test are pooled, clustered (mmseqs2 when available, else a 4-mer union-find
suited to short peptides), and whole clusters are assigned 70/15/15 to train/val/test.  Output: data/splits_ctrl/peptide_tox_hom
(task name `peptide_tox_hom`, a HARM task: add to --harm / --tasks of the analysis scripts).

    python scripts/20_resplit_d3_homology.py
"""
import argparse
import importlib.util
import json
import os

import pandas as pd

spec = importlib.util.spec_from_file_location("bc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "16_build_controls.py"))
BC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/splits/peptide_tox")
    ap.add_argument("--out", default="data/splits_ctrl/peptide_tox_hom")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(os.path.join(a.src, f"{s}.csv")) for s in ("train", "val", "test")], ignore_index=True)
    df = df.drop_duplicates("sequence").reset_index(drop=True)
    df["id"] = df["id"].astype(str)
    # peptides are short: pad those below k+2 so they stay singletons, cluster on k-mers, then split by cluster
    padded = [s if len(s) >= a.k + 2 else s + "X" * (a.k + 2) for s in df["sequence"]]
    BC.cluster = lambda seqs: (BC.mmseqs_groups(padded) if BC.shutil.which("mmseqs") else BC.kmer_groups(padded, k=a.k),
                               "mmseqs2" if BC.shutil.which("mmseqs") else f"{a.k}-mer union-find")
    out, method = BC.cluster_split(df[["id", "sequence", "label"]], a.seed)
    os.makedirs(a.out, exist_ok=True)
    info = {"clustering": method}
    for sp in ("train", "val", "test"):
        s = out[out["split"] == sp][["id", "sequence", "label"]]
        s.to_csv(os.path.join(a.out, f"{sp}.csv"), index=False)
        info[sp] = {"n": len(s), "pos": int(s["label"].sum())}
    print(json.dumps(info))
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
