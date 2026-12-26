#!/usr/bin/env python3
"""
Cluster-level 70/15/15 re-split of the cleaned D4 (signal_peptide), using the same procedure as the controls
(MMseqs2 30% identity clusters, whole clusters assigned to one split, class-balanced quotas; scripts/16_build_controls.py).
Reads the three split files, pools them, rewrites train/val/test. Requires mmseqs on PATH.
"""
import argparse, importlib.util, json, os, shutil
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data/splits/signal_peptide")
ap.add_argument("--report", default="data/d4_cleaning/resplit_report.json")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if shutil.which("mmseqs") is None and os.environ.get("ALLOW_KMER_TEST") != "1":
    raise SystemExit("mmseqs is required (the k-mer fallback would give different clusters)")
spec = importlib.util.spec_from_file_location("bc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "16_build_controls.py"))
bc = importlib.util.module_from_spec(spec); spec.loader.exec_module(bc)
df = pd.concat([pd.read_csv(os.path.join(a.data_dir, f"{s}.csv")) for s in ("train", "val", "test")], ignore_index=True)
df["id"] = df["id"].astype(str)
assert df["id"].is_unique
out, method = bc.cluster_split(df, a.seed)
rep = {"clustering": method, "seed": a.seed, "total": len(out)}
for sp in ("train", "val", "test"):
    s = out[out["split"] == sp].drop(columns=["cluster", "split"]).reset_index(drop=True)
    s.to_csv(os.path.join(a.data_dir, f"{sp}.csv"), index=False)
    rep[sp] = {"n": len(s), "frac": round(len(s) / len(out), 4), "pos": int(s["label"].sum()), "pos_frac": round(float(s["label"].mean()), 4)}
os.makedirs(os.path.dirname(a.report), exist_ok=True)
json.dump(rep, open(a.report, "w"), indent=2)
print(json.dumps(rep))
