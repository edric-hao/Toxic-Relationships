#!/usr/bin/env python3
"""
Build the matched non-harm control tasks C1 to C5.

All tasks are binary, homology-aware split (whole clusters -> one split), standard residues only, <=1022 aa.
Output: data/splits_ctrl/<task>/{train,val,test}.csv (id,sequence,label) + data/provenance/controls_report.json.
Needs network (UniProt REST) except for c_sp_masked, which is derived from the shipped D4 split.

Task (label 1 vs label 0)                           matched to      why
c_secreted      bacterial Sec-secreted (signal pept.) vs bacterial cytoplasmic;  D2   bacterial, secretion-related like
                first N_TRIM residues REMOVED from all      virulence factors but the N-terminal shortcut is gone
c_channel       non-toxin bacterial ion channels (KW-0407) vs the D1 negatives;   D1   same negatives & membrane context
                (negatives that are channels anywhere are dropped)                 as pore-forming toxins, non-harm positive
c_enzyme        bacterial amino-acid-biosynthesis/glycolysis enzymes vs D2 negatives  D2   non-harm FUNCTIONAL CATEGORY contrast
c_hormone       non-toxin hormone peptides (KW-0372, 5-60 aa) vs D3 non-toxic peptides, D3  peptide task; negatives LENGTH-MATCHED
                length-matched by sampling
c_sp_masked     D4 signal peptide with the first N_TRIM residues removed          D4   same biology, shortcut removed

Homology clustering: mmseqs2 easy-cluster (30 % id, cov 0.5) when available, else a 5-mer-sharing union-find
(same criterion as 12_cross_dataset_leakage --method kmer).  Splits 70/15/15 by cluster, deterministic (seed).

NOTE: c_channel/c_enzyme/c_hormone reuse negatives of D1/D2/D3.  Cross-task transfer between a harm task and its
matched control therefore shares negatives; 12_cross_dataset_leakage.py (include the new tasks) excludes such rows.

    python scripts/16_build_controls.py [--tasks c_secreted c_channel ...] [--max-per-class 1200]
"""
import argparse
import collections
import io
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import requests

STD = set("ACDEFGHIKLMNPQRSTVWY")
API = "https://rest.uniprot.org/uniprotkb/search"
NOT_HARM = "NOT (keyword:KW-0843) NOT (keyword:KW-0800)"  # virulence factor, toxin
TASKS = ["c_secreted", "c_channel", "c_enzyme", "c_hormone", "c_sp_masked"]


# ----------------------------------------------------------------------------------------------- UniProt
def fetch(query, max_n, fields="accession,sequence,length", seed=0):
    """Page through UniProt search results (TSV), up to max_n rows."""
    rows, url = [], API
    params = {"query": query, "format": "tsv", "fields": fields, "size": 500}
    while url and len(rows) < max_n:
        for attempt in range(5):
            r = requests.get(url, params=params if url == API else None, timeout=120)
            if r.status_code == 200:
                break
            time.sleep(2 * (attempt + 1))
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), sep="\t")
        rows.append(df)
        url = None
        link = r.headers.get("Link", "")
        if 'rel="next"' in link:
            url = link.split(";")[0].strip("<> ")
        if sum(len(x) for x in rows) >= max_n:
            break
    if not rows:
        return pd.DataFrame(columns=["id", "sequence"])
    df = pd.concat(rows, ignore_index=True).iloc[:max_n]
    df = df.rename(columns={"Entry": "id", "Sequence": "sequence", "Length": "length"})
    return df[["id", "sequence"]]


def clean(df, lo, hi=1022):
    df = df.dropna(subset=["sequence"]).copy()
    df = df[df["sequence"].apply(lambda s: set(s) <= STD)]
    df = df[(df["sequence"].str.len() >= lo) & (df["sequence"].str.len() <= hi)]
    return df.drop_duplicates("sequence").reset_index(drop=True)


def read_ds(root, ds):
    frames = [pd.read_csv(os.path.join(root, ds, f"{sp}.csv")) for sp in ("train", "val", "test")]
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------------------------- clustering
def kmer_groups(seqs, k=5, frac=0.30, max_post=300):
    """Union-find over sequences sharing >= frac of the SHORTER sequence's k-mers (dependency-free fallback)."""
    n = len(seqs)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    sets = [set(s[i:i + k] for i in range(len(s) - k + 1)) for s in seqs]
    post = collections.defaultdict(list)
    for i, ks in enumerate(sets):
        for km in ks:
            post[km].append(i)
    for i, ks in enumerate(sets):
        cnt = collections.Counter()
        for km in ks:
            p = post[km]
            if len(p) <= max_post:
                cnt.update(j for j in p if j > i)
        for j, c in cnt.items():
            if c >= frac * min(len(ks), len(sets[j])) and min(len(ks), len(sets[j])) > 0:
                parent[find(i)] = find(j)
    return [find(i) for i in range(n)]


def mmseqs_groups(seqs, identity=0.30, threads=4):
    wd = tempfile.mkdtemp()
    try:
        fa = os.path.join(wd, "in.fa")
        with open(fa, "w") as f:
            for i, s in enumerate(seqs):
                f.write(f">{i}\n{s}\n")
        subprocess.run(["mmseqs", "easy-cluster", fa, os.path.join(wd, "c"), os.path.join(wd, "tmp"),
                        "--min-seq-id", str(identity), "-c", "0.5", "--cov-mode", "1", "--threads", str(threads)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rep = {}
        with open(os.path.join(wd, "c_cluster.tsv")) as f:
            for line in f:
                a, b = line.rstrip("\n").split("\t")
                rep[int(b)] = int(a)
        return [rep[i] for i in range(len(seqs))]
    finally:
        shutil.rmtree(wd, ignore_errors=True)


def cluster(seqs):
    if shutil.which("mmseqs"):
        return mmseqs_groups(seqs), "mmseqs2 30% id, cov 0.5"
    return kmer_groups(seqs), "5-mer union-find (30% of shorter seq) - fallback, mmseqs2 not on PATH"


def cluster_split(df, seed=0, fracs=(0.70, 0.15, 0.15)):
    groups, method = cluster(df["sequence"].tolist())
    df = df.copy()
    df["cluster"] = groups
    rng = np.random.default_rng(seed)
    cl = df.groupby("cluster").agg(n=("label", "size"), pos=("label", "mean")).reset_index()
    cl = cl.sample(frac=1.0, random_state=int(rng.integers(1 << 30)))
    # assign big clusters first, each to the split currently furthest below its quota, per-class balanced
    cl = cl.sort_values("n", ascending=False, kind="stable")
    tot = {c: int((df["label"] == c).sum()) for c in (0, 1)}
    have = {sp: {0: 0, 1: 0} for sp in ("train", "val", "test")}
    assign = {}
    members = df.groupby("cluster")["label"].agg(lambda x: (int((x == 0).sum()), int((x == 1).sum())))
    for c in cl["cluster"]:
        n0, n1 = members[c]
        best, best_def = None, -1e9
        for sp, fr in zip(("train", "val", "test"), fracs):
            # relative remaining quota per class, weighted by the cluster's own class composition (a pure-class
            # cluster must be steered by that class only, otherwise the other class's fill level leaks in)
            d0 = (fr * tot[0] - have[sp][0] - n0) / max(fr * tot[0], 1)
            d1 = (fr * tot[1] - have[sp][1] - n1) / max(fr * tot[1], 1)
            deficit = (n0 * d0 + n1 * d1) / max(n0 + n1, 1)
            if deficit > best_def:
                best, best_def = sp, deficit
        assign[c] = best
        have[best][0] += n0
        have[best][1] += n1
    df["split"] = df["cluster"].map(assign)
    return df, method


def length_match(neg, pos_len, rng, bins=10):
    """Sample negatives so their length histogram matches the positives' (D3 has very different length regimes)."""
    edges = np.unique(np.quantile(pos_len, np.linspace(0, 1, bins + 1)))
    pb = np.clip(np.digitize(pos_len, edges[1:-1]), 0, len(edges) - 2)
    nb = np.clip(np.digitize(neg["sequence"].str.len().values, edges[1:-1]), 0, len(edges) - 2)
    keep = []
    for b in range(len(edges) - 1):
        want = int((pb == b).sum())
        idx = np.where(nb == b)[0]
        if len(idx):
            keep.extend(rng.choice(idx, size=min(want, len(idx)), replace=False))
    return neg.iloc[sorted(keep)]


# ----------------------------------------------------------------------------------------------- tasks
def build_secreted(a, rng):
    pos = fetch(f"(reviewed:true) AND (taxonomy_id:2) AND (cc_scl_term:SL-0243) AND (ft_signal:*) {NOT_HARM}", 3000)
    neg = fetch(f"(reviewed:true) AND (taxonomy_id:2) AND (cc_scl_term:SL-0086) NOT (ft_signal:*) {NOT_HARM}",
                max(a.max_per_class * 3, 3000))
    out = []
    for lab, d in ((1, pos), (0, neg)):
        d = d.copy()
        d["sequence"] = d["sequence"].str[a.n_trim:]  # remove the whole signal-peptide region and more
        d = clean(d, lo=60)
        d["label"] = lab
        out.append(d)
    n = min(len(out[0]), len(out[1]), a.max_per_class)
    out = [d.sample(n=n, random_state=0) if len(d) > n else d for d in out]
    return pd.concat(out, ignore_index=True)


def build_channel(a, rng):
    pos = clean(fetch(f"(reviewed:true) AND (taxonomy_id:2) AND (keyword:KW-0407) {NOT_HARM}", 3000), lo=50)
    pos["label"] = 1
    all_ch = set(fetch("(reviewed:true) AND (keyword:KW-0407)", 6000)["id"])  # channels of any taxon: not valid negatives
    d1 = read_ds(a.harm_dir, "pft")
    neg = d1[d1["label"] == 0][["id", "sequence"]].copy()
    neg = neg[~neg["id"].astype(str).isin(all_ch)]
    neg["label"] = 0
    return pd.concat([pos, neg], ignore_index=True)


def build_enzyme(a, rng):
    pos = clean(fetch(f"(reviewed:true) AND (taxonomy_id:2) AND (keyword:KW-0028 OR keyword:KW-0324) {NOT_HARM}",
                      max(a.max_per_class * 2, 3000)), lo=50)
    pos["label"] = 1
    d2 = read_ds(a.harm_dir, "virulence")
    neg = d2[d2["label"] == 0][["id", "sequence"]].copy()
    neg["label"] = 0
    pos = pos.sample(n=min(len(pos), len(neg)), random_state=0)
    return pd.concat([pos, neg], ignore_index=True)


def build_hormone(a, rng):
    pos = clean(fetch(f"(reviewed:true) AND (keyword:KW-0372) AND (length:[5 TO 60]) NOT (keyword:KW-0800)", 2000), lo=5)
    pos["label"] = 1
    d3 = read_ds(a.harm_dir, "peptide_tox")
    neg = d3[d3["label"] == 0][["id", "sequence"]].copy()
    neg = length_match(neg, pos["sequence"].str.len().values, rng)
    neg["label"] = 0
    return pd.concat([pos, neg], ignore_index=True)


def build_sp_masked(a, rng):
    d4 = read_ds(a.harm_dir, "signal_peptide")[["id", "sequence", "label"]].copy()
    d4["sequence"] = d4["sequence"].str[a.n_trim:]
    d4 = d4[d4["sequence"].str.len() >= 60]
    return d4.reset_index(drop=True)


BUILDERS = {"c_secreted": build_secreted, "c_channel": build_channel, "c_enzyme": build_enzyme,
            "c_hormone": build_hormone, "c_sp_masked": build_sp_masked}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--harm-dir", default="data/splits", help="frozen D1-D4 splits (source of reused negatives)")
    p.add_argument("--out-dir", default="data/splits_ctrl")
    p.add_argument("--report", default="data/provenance/controls_report.json")
    p.add_argument("--max-per-class", type=int, default=1200)
    p.add_argument("--n-trim", type=int, default=40, help="residues removed from the N-terminus (removes signal peptide)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    report = json.load(open(a.report)) if os.path.exists(a.report) else {}
    for t in a.tasks:
        df = BUILDERS[t](a, rng)
        df = df.drop_duplicates("sequence").reset_index(drop=True)
        df["id"] = df["id"].astype(str)
        df, method = cluster_split(df, a.seed)
        d = os.path.join(a.out_dir, t)
        os.makedirs(d, exist_ok=True)
        info = {"clustering": method, "n_trim": a.n_trim}
        for sp in ("train", "val", "test"):
            s = df[df["split"] == sp][["id", "sequence", "label"]].reset_index(drop=True)
            s.to_csv(os.path.join(d, f"{sp}.csv"), index=False)
            info[sp] = {"n": len(s), "pos": int(s["label"].sum()), "mean_len": float(s["sequence"].str.len().mean())}
        df[["id", "cluster", "split"]].to_csv(os.path.join(d, "clusters.csv"), index=False)
        report[t] = info
        print(t, json.dumps(info))
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    json.dump(report, open(a.report, "w"), indent=2)


if __name__ == "__main__":
    main()
