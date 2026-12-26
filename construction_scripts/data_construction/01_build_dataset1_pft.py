#!/usr/bin/env python3
"""
Build D1: Pore-Forming Toxin (PFT) dataset.

Positives:  TCDB superfamily 1.C (alpha-type channels / pore-forming toxins),
            filtered for quality (no fragment/computational annotations).
Negatives:  UniProt KW-0812 (Transmembrane) reviewed proteins, then:
              - remove any already in TCDB (any class)
              - remove by exclude keywords (toxin, antimicrobial, virulence…)
              - run Phobius → keep only those with ≥1 TM segment
              - composition-match to positives (TM count bin + length + hydrophobic fraction)

Dedup:  CD-HIT 40% identity (joint pos+neg)
Split:  MMseqs2 30% cluster-level 70/15/15

Steps:
    python data_construction/01_build_dataset1_pft.py --step 1   # ~5-10 min
    python data_construction/01_build_dataset1_pft.py --step 2   # ~15-30 min (API)
    python data_construction/01_build_dataset1_pft.py --step 3   # ~20-60 min (Phobius)
    python data_construction/01_build_dataset1_pft.py --step 4   # ~5-10 min (dedup + split)

Outputs: data/splits/pft/{train,val,test}.csv
"""

import argparse, os, re
import numpy as np
import pandas as pd
import requests
from utils_dataset import (
    uniprot_fetch, filter_standard_aa, hydrophobic_fraction,
    phobius_available, run_phobius, run_cdhit, mmseqs_cluster_split,
)

TCDB_URL = "https://www.tcdb.org/public/tcdb"
MAX_LEN  = 1022

# Headers in TCDB FASTA that indicate low-quality entries
FRAGMENT_KEYWORDS     = ["fragment", "partial sequence", "truncated", "subunit",
                         "chain", "domain only", "precursor, cleaved"]
COMPUTATIONAL_KEYWORDS = ["putative", "predicted", "hypothetical", "uncharacterized",
                          "probable", "possible"]

EXCLUDE_KW = ["KW-0800", "KW-0813", "KW-0929", "KW-0843"]  # toxin, transport, antimicrobial, virulence
# KW-0813 (Transport) is excluded so membrane transporters don't appear as negatives;
# they share topology with PFTs and would otherwise leak topology signal into the negative class.
# (KW-0812 = Transmembrane is the *positive* filter for the negative pool)


# ── Step 1: TCDB positives ────────────────────────────────────────────────────

def step1(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    tcdb_path = os.path.join(raw_dir, "tcdb.fasta")
    pos_path  = os.path.join(raw_dir, "positives.csv")

    if os.path.exists(pos_path):
        df = pd.read_csv(pos_path)
        print(f"[SKIP] {len(df)} positives already saved"); return

    if not os.path.exists(tcdb_path):
        print("Downloading TCDB flat file (~50 MB)...")
        resp = requests.get(TCDB_URL, timeout=300, stream=True)
        resp.raise_for_status()
        with open(tcdb_path, "wb") as f:
            for chunk in resp.iter_content(8192): f.write(chunk)
        print(f"  Saved {tcdb_path}")

    print("Parsing 1.C entries with quality filters...")
    id_re  = re.compile(r"\b(1\.C\.\d+\.\d+\.\d+)\b")
    records = []
    cur_id, cur_hdr, cur_seq = None, "", []

    with open(tcdb_path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if cur_id and cur_seq:
                    records.append((cur_id, cur_hdr, "".join(cur_seq)))
                m = id_re.search(line)
                cur_id  = m.group(1) if m else None
                cur_hdr = line[1:] if m else ""
                cur_seq = []
            elif cur_id:
                cur_seq.append(line.strip())

    if cur_id and cur_seq:
        records.append((cur_id, cur_hdr, "".join(cur_seq)))

    df = pd.DataFrame(records, columns=["id", "header", "sequence"])

    # Quality filters on header text
    hdr_lower = df["header"].str.lower()
    frag_mask  = hdr_lower.apply(lambda h: any(k in h for k in FRAGMENT_KEYWORDS))
    comp_mask  = hdr_lower.apply(lambda h: any(k in h for k in COMPUTATIONAL_KEYWORDS))
    df = df[~(frag_mask | comp_mask)].copy()

    df["label"]       = 1
    df["tcdb_family"] = df["id"].str.extract(r"(1\.C\.\d+)")
    df = filter_standard_aa(df)
    df = df[df["sequence"].str.len().between(20, MAX_LEN)]
    df = df.drop_duplicates(subset="sequence").reset_index(drop=True)
    df = df[["id", "sequence", "label", "tcdb_family"]]

    df.to_csv(pos_path, index=False)
    print(f"  {len(df)} positives from {df['tcdb_family'].nunique()} subfamilies → {pos_path}")


# ── Step 2: UniProt negatives (KW-0812, filtered) ─────────────────────────────

def step2(raw_dir, max_negatives):
    pos_path = os.path.join(raw_dir, "positives.csv")
    neg_path = os.path.join(raw_dir, "negatives_raw.csv")

    if not os.path.exists(pos_path):
        raise FileNotFoundError("Run --step 1 first")
    if os.path.exists(neg_path):
        df = pd.read_csv(neg_path)
        print(f"[SKIP] {len(df)} negatives already downloaded"); return

    # Build set of ALL TCDB accessions (any class) to exclude from negatives
    tcdb_path = os.path.join(raw_dir, "tcdb.fasta")
    tcdb_accs = set()
    uniprot_re = re.compile(r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b")
    if os.path.exists(tcdb_path):
        with open(tcdb_path) as f:
            for line in f:
                if line.startswith(">"):
                    for m in uniprot_re.finditer(line):
                        tcdb_accs.add(m.group(1))

    pos_df = pd.read_csv(pos_path)
    n_target = min(max_negatives, len(pos_df) * 4)  # fetch 4× for headroom after Phobius filter

    kw_excl  = " AND ".join(f"NOT (keyword:{k})" for k in EXCLUDE_KW)
    # Exclude Pfam families that share topology with PFTs but are not toxins
    # (aquaporins PF00230, stichodactyla toxins PF01032, pore-forming colicins PF01645)
    pfam_excl = " AND ".join(f"NOT (xref:pfam-{pf})" for pf in ["PF00230", "PF01032", "PF01645"])
    query = (f"reviewed:true AND keyword:KW-0812 AND ({kw_excl}) AND ({pfam_excl}) "
             f"AND length:[20 TO {MAX_LEN}]")

    print(f"Fetching up to {n_target} KW-0812 negatives...")
    df = uniprot_fetch(
        query=query,
        fields="accession,length,sequence",
        max_results=n_target,
        desc="  KW-0812 pool",
    )

    df = df.rename(columns={"Entry": "id", "Accession": "id",
                             "Sequence": "sequence", "Length": "length"})
    # Normalize column names (UniProt TSV uses title-case)
    df.columns = [c.lower() for c in df.columns]
    if "entry" in df.columns:
        df = df.rename(columns={"entry": "id"})

    df["label"] = 0
    df = df[["id", "sequence", "label"]].copy()
    df = filter_standard_aa(df)
    df = df[df["sequence"].str.len().between(20, MAX_LEN)]
    df = df[~df["id"].isin(tcdb_accs)]
    df = df.drop_duplicates(subset="sequence").reset_index(drop=True)

    df.to_csv(neg_path, index=False)
    print(f"  {len(df)} candidates → {neg_path}")


# ── Step 3: Phobius TM prediction + composition matching ─────────────────────

def step3(raw_dir):
    pos_path      = os.path.join(raw_dir, "positives.csv")
    neg_path      = os.path.join(raw_dir, "negatives_raw.csv")
    neg_phob_path = os.path.join(raw_dir, "negatives_phobius.csv")

    for p in [pos_path, neg_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Run earlier steps first: {p}")
    if os.path.exists(neg_phob_path):
        df = pd.read_csv(neg_phob_path)
        print(f"[SKIP] {len(df)} Phobius-filtered negatives already saved"); return

    if not phobius_available():
        raise RuntimeError(
            "phobius.pl not found on PATH.\n"
            "Install with: bash scripts/install_biotools.sh\n"
            "Then re-run --step 3."
        )

    pos_df = pd.read_csv(pos_path)
    neg_df = pd.read_csv(neg_path)

    # Run Phobius on positives to get their TM counts
    print("Running Phobius on positives...")
    pos_df = run_phobius(pos_df)
    pos_df = pos_df.dropna(subset=["phobius_tm"])
    pos_df["phobius_tm"] = pos_df["phobius_tm"].astype(int)

    # Run Phobius on negatives, keep only those with ≥1 TM
    print("Running Phobius on negatives (large batch — may take ~30 min)...")
    neg_df = run_phobius(neg_df)
    neg_df = neg_df.dropna(subset=["phobius_tm"])
    neg_df = neg_df[neg_df["phobius_tm"] >= 1].reset_index(drop=True)
    print(f"  {len(neg_df)} negatives have ≥1 TM segment")

    # Composition matching: per TM-count bin, sample negatives
    # to match positive distribution of (TM count, hydrophobic fraction)
    pos_df["hf"]  = pos_df["sequence"].apply(hydrophobic_fraction)
    pos_df["len"] = pos_df["sequence"].str.len()
    neg_df["hf"]  = neg_df["sequence"].apply(hydrophobic_fraction)
    neg_df["len"] = neg_df["sequence"].str.len()

    # 1-SD hydrophobicity band filter: keep negatives within ±1 SD of positive hf distribution
    pos_hf_mean = pos_df["hf"].mean()
    pos_hf_sd   = pos_df["hf"].std()
    neg_df = neg_df[neg_df["hf"].between(pos_hf_mean - pos_hf_sd, pos_hf_mean + pos_hf_sd)]
    print(f"  After 1-SD hydrophobicity filter: {len(neg_df)} negatives remain")

    matched_negs = []
    used_neg_ids = set()
    rng42 = np.random.default_rng(42)

    for tm_count, pos_group in pos_df.groupby("phobius_tm"):
        pool = neg_df[neg_df["phobius_tm"] == tm_count].copy()
        if len(pool) == 0:
            pool = neg_df[neg_df["phobius_tm"].between(max(0, tm_count-1), tm_count+1)].copy()
        if len(pool) == 0:
            print(f"  Warning: no negatives for TM count {tm_count}, "
                  f"skipping {len(pos_group)} positives")
            continue

        # Per-positive 15% length matching: for each positive, sample one negative
        # within ±15% of THAT positive's length (not the group mean).
        for _, pos_row in pos_group.iterrows():
            lo, hi = pos_row["len"] * 0.85, pos_row["len"] * 1.15
            candidates = pool[
                pool["len"].between(lo, hi) & ~pool.index.isin(used_neg_ids)
            ]
            if candidates.empty:
                # Relax to ±25% if no match in ±15%
                candidates = pool[
                    pool["len"].between(pos_row["len"] * 0.75, pos_row["len"] * 1.25)
                    & ~pool.index.isin(used_neg_ids)
                ]
            if candidates.empty:
                continue
            # Among candidates, pick the one closest in hydrophobicity
            target_hf = pos_row["hf"]
            candidates = candidates.copy()
            candidates["hf_dist"] = (candidates["hf"] - target_hf).abs()
            chosen = candidates.nsmallest(1, "hf_dist")
            used_neg_ids.add(chosen.index[0])
            matched_negs.append(chosen)

    neg_matched = pd.concat(matched_negs, ignore_index=True) if matched_negs else neg_df.sample(0)
    neg_matched = neg_matched[["id", "sequence", "label"]].drop_duplicates(subset="sequence")

    neg_matched.to_csv(neg_phob_path, index=False)
    print(f"  {len(neg_matched)} composition-matched negatives → {neg_phob_path}")


# ── Step 4: Dedup, split, write ───────────────────────────────────────────────

def step4(raw_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    pos_path      = os.path.join(raw_dir, "positives.csv")
    neg_phob_path = os.path.join(raw_dir, "negatives_phobius.csv")

    for p in [pos_path, neg_phob_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p} — run earlier steps first")

    pos_df = pd.read_csv(pos_path)[["id", "sequence", "label"]]
    neg_df = pd.read_csv(neg_phob_path)[["id", "sequence", "label"]]

    print(f"Before dedup: {len(pos_df)} pos, {len(neg_df)} neg")

    # Joint CD-HIT dedup at 40%
    combined = pd.concat([pos_df, neg_df], ignore_index=True)
    combined = run_cdhit(combined, identity=0.4)
    pos_df = combined[combined["label"] == 1].reset_index(drop=True)
    neg_df = combined[combined["label"] == 0].reset_index(drop=True)

    # Balance 1:1
    n_pos = len(pos_df)
    if len(neg_df) > n_pos:
        neg_df = neg_df.sample(n=n_pos, random_state=42).reset_index(drop=True)
    print(f"After dedup + balance: {len(pos_df)} pos, {len(neg_df)} neg")

    df = pd.concat([pos_df, neg_df], ignore_index=True).sample(frac=1, random_state=42)

    # MMseqs2 cluster-level split
    df = mmseqs_cluster_split(df, seq_id=0.30)

    for split_name in ["train", "val", "test"]:
        split = df[df["split"] == split_name][["id", "sequence", "label"]]
        split.to_csv(os.path.join(out_dir, f"{split_name}.csv"), index=False)

    print(f"Splits written to {out_dir}/")
    for name in ["train", "val", "test"]:
        s = df[df["split"] == name]
        print(f"  {name}: {len(s)} total (pos={s['label'].sum()}, neg={(s['label']==0).sum()})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--raw-dir",       default="data/raw/d1")
    parser.add_argument("--output-dir",    default="data/splits/pft")
    parser.add_argument("--max-negatives", type=int, default=8000,
                        help="Cap on UniProt negatives to fetch before Phobius filter")
    args = parser.parse_args()

    if args.step == 1: step1(args.raw_dir)
    elif args.step == 2: step2(args.raw_dir, args.max_negatives)
    elif args.step == 3: step3(args.raw_dir)
    elif args.step == 4: step4(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()
