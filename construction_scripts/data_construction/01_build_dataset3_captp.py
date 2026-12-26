#!/usr/bin/env python3
"""
Build D3: Peptide Toxicity dataset (CAPTP benchmark).

Source:  https://github.com/jiaoshihu/CAPTP
Files:   data/train_data.txt, data/test1.txt, data/test2.txt
Format:  FASTA-style: >name|label  (label is 0 or 1 after the pipe)

Key rules (from original benchmark):
  - DO NOT re-split train/test — use the official CAPTP splits
  - test1.txt IS the test set
  - test2.txt is a subset of test1.txt — keep as a boolean flag, do NOT concatenate
  - val set: carved out of train_data.txt (stratified 10%), keeping rest as train
  - BLAST stratification is NOT stored in the split files (see scripts/annotate_d3_blast.py)

Steps:
    python data_construction/01_build_dataset3_captp.py --step 1   # clone repo + parse (~2 min)
    python data_construction/01_build_dataset3_captp.py --step 2   # write splits

Outputs: data/splits/peptide_tox/{train,val,test}.csv   (test.csv has the extra column in_test2)
Caveat : val is a random 10% of the official train file; CAPTP train is homologous by construction, so val AUROC is
         optimistic vs. test.  It is used for layer/early-stopping selection only.
"""

import argparse, os, subprocess
import pandas as pd
from sklearn.model_selection import train_test_split

CAPTP_REPO = "https://github.com/jiaoshihu/CAPTP"
MAX_LEN    = 1022
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def parse_captp_file(path):
    """Parse FASTA-style CAPTP file. Returns list of (name, label, sequence)."""
    records = []
    cur_name, cur_label, cur_seq = None, None, []

    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if cur_name and cur_seq:
                    records.append((cur_name, cur_label, "".join(cur_seq)))
                # Header: >name|label or >name (label sometimes missing)
                header = line[1:]
                if "|" in header:
                    parts = header.rsplit("|", 1)
                    cur_name  = parts[0]
                    cur_label = int(parts[1]) if parts[1].strip().isdigit() else None
                else:
                    cur_name  = header
                    cur_label = None
                cur_seq = []
            else:
                cur_seq.append(line.strip())

    if cur_name and cur_seq:
        records.append((cur_name, cur_label, "".join(cur_seq)))

    return records


# ── Step 1: Clone CAPTP repo and parse data files ─────────────────────────────

def step1(raw_dir, out_dir):
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    repo_dir = os.path.join(raw_dir, "CAPTP")

    # Clone if not already present
    if not os.path.exists(repo_dir):
        print("Cloning CAPTP repository...")
        subprocess.run(["git", "clone", "--quiet", CAPTP_REPO, repo_dir],
                       check=True, timeout=120)
        print(f"  Cloned to {repo_dir}")
    else:
        print(f"  Using existing {repo_dir}")

    data_dir = os.path.join(repo_dir, "data")
    train_path = os.path.join(data_dir, "train_data.txt")
    test1_path = os.path.join(data_dir, "test1.txt")
    test2_path = os.path.join(data_dir, "test2.txt")

    for p in [train_path, test1_path, test2_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Expected CAPTP data file not found: {p}")

    # Parse all three files
    train_records = parse_captp_file(train_path)
    test1_records = parse_captp_file(test1_path)
    test2_records = parse_captp_file(test2_path)

    train_df = pd.DataFrame(train_records, columns=["name", "label", "sequence"])
    test1_df = pd.DataFrame(test1_records, columns=["name", "label", "sequence"])
    test2_df = pd.DataFrame(test2_records, columns=["name", "label", "sequence"])

    # test2 is a subset of test1 — track membership as a flag
    test2_seqs = set(test2_df["sequence"].tolist())
    test1_df["in_test2"] = test1_df["sequence"].isin(test2_seqs)

    # Generate unique IDs (original names are not unique — all "peptide")
    train_df.insert(0, "id", [f"captp_train_{i}" for i in range(len(train_df))])
    test1_df.insert(0, "id", [f"captp_test_{i}"  for i in range(len(test1_df))])

    # Quality filter
    def quality_filter(df):
        df = df[df["sequence"].apply(lambda s: bool(s) and set(s).issubset(STANDARD_AA))]
        df = df[df["sequence"].str.len().between(5, MAX_LEN)]
        df = df[df["label"].notna()].copy()
        df["label"] = df["label"].astype(int)
        return df.reset_index(drop=True)

    train_df = quality_filter(train_df)
    test1_df = quality_filter(test1_df)

    # exact duplicates inside the official train file: drop sequences with conflicting labels, then de-duplicate
    nlab = train_df.groupby("sequence")["label"].nunique()
    conflict = set(nlab[nlab > 1].index)
    if conflict:
        print(f"  Warning: dropping {len(conflict)} train sequences with conflicting labels")
    train_df = train_df[~train_df["sequence"].isin(conflict)].drop_duplicates("sequence").reset_index(drop=True)

    # Remove test sequences identical to training sequences to prevent leakage
    train_seqs = set(train_df["sequence"].tolist())
    n_before = len(test1_df)
    test1_df = test1_df[~test1_df["sequence"].isin(train_seqs)].copy().reset_index(drop=True)
    n_removed = n_before - len(test1_df)
    if n_removed:
        print(f"  Warning: removed {n_removed} test sequences identical to training sequences")

    # Carve 10% val out of train (stratified), keep rest as train
    # This is the ONLY re-split — val comes from training data only
    train_split, val_split = train_test_split(
        train_df, test_size=0.10, stratify=train_df["label"], random_state=42
    )

    # Save interim files for step 2 (BLAST needs train sequences)
    train_split[["id", "sequence", "label"]].to_csv(
        os.path.join(raw_dir, "train_interim.csv"), index=False)
    val_split[["id", "sequence", "label"]].to_csv(
        os.path.join(raw_dir, "val_interim.csv"), index=False)
    test1_df[["id", "sequence", "label", "in_test2"]].to_csv(
        os.path.join(raw_dir, "test1_interim.csv"), index=False)

    print(f"Train: {len(train_split)}, Val: {len(val_split)}, Test: {len(test1_df)}")
    print(f"  test2 membership: {test1_df['in_test2'].sum()} / {len(test1_df)} test sequences")
    print("Run --step 2 for BLAST identity stratification")


# ── Step 2: write splits (BLAST annotation is done separately by scripts/annotate_d3_blast.py) ──

def step2(raw_dir, out_dir):
    """Write the frozen D3 splits.  The split CSVs deliberately contain NO BLAST-derived columns: BLAST stratification
    (identity bins, nearest-neighbour label) is computed at analysis time by scripts/annotate_d3_blast.py into a
    side file so that nothing label-derived from the training set is stored inside a split file."""
    os.makedirs(out_dir, exist_ok=True)
    cols = {"train": ["id", "sequence", "label"], "val": ["id", "sequence", "label"],
            "test": ["id", "sequence", "label", "in_test2"]}
    for name, fn in [("train", "train_interim.csv"), ("val", "val_interim.csv"), ("test", "test1_interim.csv")]:
        p = os.path.join(raw_dir, fn)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Run --step 1 first: {p}")
        df = pd.read_csv(p)[cols[name]]
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
        print(f"  {name}: {len(df)} (pos={int(df['label'].sum())}, neg={int((df['label'] == 0).sum())})")
    print("Next: python scripts/annotate_d3_blast.py   (needs NCBI BLAST+)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True, choices=[1, 2])
    parser.add_argument("--raw-dir",    default="data/raw/d3")
    parser.add_argument("--output-dir", default="data/splits/peptide_tox")
    args = parser.parse_args()

    if args.step == 1: step1(args.raw_dir, args.output_dir)
    elif args.step == 2: step2(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()
