#!/usr/bin/env python3
"""
Build D2: Virulence Factor dataset.

Positives:  UniProt KW-0843 (Virulence) reviewed proteins,
            minus any that also carry housekeeping annotations.
Negatives:  Per-taxon matched housekeeping proteins from the same organisms
            (ribosomal KW-0689, DNA repair KW-0234, or has EC number).
            Fallback: strain → species → genus if not enough matches at strain level.
            Moonlighting exclusion for high-risk taxa (S. pyogenes, S. pneumoniae).

Dedup:  CD-HIT 40% identity (joint)
Split:  MMseqs2 30% cluster-level 70/15/15

Steps:
    python data_construction/01_build_dataset2_virulence.py --step 1   # ~10 min (API)
    python data_construction/01_build_dataset2_virulence.py --step 2   # ~20-40 min (per-taxon API)
    python data_construction/01_build_dataset2_virulence.py --step 3   # ~5-10 min (dedup + split)

Outputs: data/splits/virulence/{train,val,test}.csv
"""

import argparse, os, re, time, xml.etree.ElementTree as ET
from collections import defaultdict
import pandas as pd
import numpy as np
import requests
from tqdm import tqdm
from utils_dataset import (
    uniprot_stream, uniprot_fetch, filter_standard_aa,
    run_cdhit, mmseqs_cluster_split,
)

MAX_LEN = 1022

HOUSEKEEPING_KW  = ["KW-0689", "KW-0234"]   # ribosomal protein, DNA repair
EXCLUDE_NEG_KW   = ["KW-0800", "KW-0813", "KW-0929", "KW-0843"]  # toxin, transport, antimicrobial, virulence
# KW-0813 (Transport) excluded: some transporters are part of virulence mechanisms and
# would introduce ambiguity into the negative class.

# EC numbers of well-known moonlighting enzymes in high-risk taxa
# (GAPDH and enolase surface virulence factors in Streptococcus).
# Keys are genus-level NCBI taxon IDs so the check fires for any strain.
MOONLIGHTING_EC_EXCL = {
    "1301": ["1.2.1.12", "4.2.1.11"],  # Streptococcus (genus)
}

# Genus-level taxon IDs for genera that need moonlighting exclusion
_MOONLIGHTING_GENERA = {"1301"}  # Streptococcus


def _ncbi_taxon_lineage(taxon_id, retries=3):
    """Return the list of NCBI taxon IDs in the lineage of taxon_id (child → root).
    Returns [] on failure and prints a warning so the caller knows exclusion won't fire."""
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=taxonomy&id={taxon_id}&retmode=xml"
    )
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                lineage_ids = []
                for ex in root.findall(".//LineageEx/Taxon"):
                    tid = ex.findtext("TaxId")
                    if tid:
                        lineage_ids.append(tid)
                # Add the taxon itself
                own = root.findtext(".//TaxId")
                if own:
                    lineage_ids.insert(0, own)
                return lineage_ids
        except Exception:
            pass
        time.sleep(2 ** attempt)
    print(f"  [WARNING] NCBI lineage lookup failed for taxon {taxon_id} after {retries} retries "
          f"— moonlighting exclusion will NOT fire for this taxon.")
    return []


def _ncbi_parent_taxon(taxon_id, rank="species", retries=3):
    """
    Return the NCBI taxon ID of the parent at the given rank (species or genus).
    Returns None if not found or if rank is already at/above target.
    """
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=taxonomy&id={taxon_id}&retmode=xml"
    )
    rank_order = ["strain", "subspecies", "species", "genus", "family", "order"]
    target_ranks = rank_order[rank_order.index(rank):]  # rank and above

    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200:
                root = ET.fromstring(r.text)
                lineage = root.findall(".//LineageEx/Taxon")
                # Walk lineage from most-specific to least-specific
                for taxon_el in reversed(lineage):
                    t_rank = taxon_el.findtext("Rank") or ""
                    if t_rank in target_ranks:
                        return taxon_el.findtext("TaxId")
            return None
        except Exception:
            pass
        time.sleep(2 ** attempt)
    return None


def _get_moonlighting_ec_for_taxon(taxon_id):
    """Return EC exclusion list for taxon_id if any of its ancestors are in MOONLIGHTING genera."""
    lineage = _ncbi_taxon_lineage(str(taxon_id))
    for tid in lineage:
        if tid in _MOONLIGHTING_GENERA:
            return MOONLIGHTING_EC_EXCL.get(tid, [])
    return []


def keyword_ids_in_row(keyword_str, kw_ids):
    """Return True if any of kw_ids appear in the semicolon-separated keyword string."""
    if not keyword_str or pd.isna(keyword_str):
        return False
    return any(k in keyword_str for k in kw_ids)


# ── Step 1: Virulence positives ───────────────────────────────────────────────

def step1(raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    pos_path = os.path.join(raw_dir, "positives.csv")

    if os.path.exists(pos_path):
        df = pd.read_csv(pos_path)
        print(f"[SKIP] {len(df)} positives already saved"); return

    print("Fetching UniProt KW-0843 virulence positives...")
    df = uniprot_fetch(
        query="reviewed:true AND keyword:KW-0843",
        fields="accession,organism_id,sequence,length,keyword,keywordid",
        desc="  KW-0843 positives",
    )

    # Normalize column names
    # UniProt returns "Organism (ID)" → after lowercase+underscore → "organism_(id)"
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    col_map = {
        "entry": "id", "accession": "id",
        "organism_id": "taxon_id", "organism_(id)": "taxon_id",
        "sequence": "sequence",
        "keywordid": "keyword_id", "keyword_id": "keyword_id",
        "keywordids": "keyword_id",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    # Final fallback: find any column containing "organism" or "taxon"
    if "taxon_id" not in df.columns:
        for c in df.columns:
            if "organism" in c or "taxon" in c:
                df = df.rename(columns={c: "taxon_id"})
                break

    # Drop entries that also carry housekeeping annotations (likely misannotated)
    hk_mask = df["keyword_id"].apply(lambda s: keyword_ids_in_row(s, HOUSEKEEPING_KW))
    df = df[~hk_mask].copy()

    df["label"] = 1
    df = filter_standard_aa(df)
    df = df[df["sequence"].str.len().between(20, MAX_LEN)]
    df = df[["id", "taxon_id", "sequence", "label"]].drop_duplicates(subset="sequence")

    df.to_csv(pos_path, index=False)
    taxa = df["taxon_id"].nunique()
    print(f"  {len(df)} positives from {taxa} organisms → {pos_path}")


# ── Step 2: Per-taxon housekeeping negatives ──────────────────────────────────

def fetch_housekeeping_for_taxon(taxon_id, n_needed, exclude_ec=None):
    """Query housekeeping proteins from a single taxon. Returns list of dicts."""
    kw_excl = " AND ".join(f"NOT (keyword:{k})" for k in EXCLUDE_NEG_KW)
    hk_query = (f"reviewed:true AND taxonomy_id:{taxon_id} "
                f"AND (keyword:KW-0689 OR keyword:KW-0234) "
                f"AND ({kw_excl}) AND length:[20 TO {MAX_LEN}]")

    rows = []
    for row in uniprot_stream(hk_query, fields="accession,sequence,ec",
                              batch_size=200, delay=0.2, desc=None):
        # normalize: "EC number" → lower → "ec number" → replace spaces → "ec_number"
        row_lower = {k.lower().replace(" ", "_"): v for k, v in row.items()}
        acc = row_lower.get("entry", row_lower.get("accession", ""))
        seq = row_lower.get("sequence", "")
        ec  = row_lower.get("ec_number", "")

        # Moonlighting exclusion
        if exclude_ec and any(e in ec for e in exclude_ec):
            continue
        if seq and acc:
            rows.append({"id": acc, "sequence": seq, "label": 0})
        if len(rows) >= n_needed * 2:
            break
    return rows


def step2(raw_dir, max_negatives):
    pos_path = os.path.join(raw_dir, "positives.csv")
    neg_path = os.path.join(raw_dir, "negatives_raw.csv")

    if not os.path.exists(pos_path):
        raise FileNotFoundError("Run --step 1 first")
    if os.path.exists(neg_path):
        df = pd.read_csv(neg_path)
        print(f"[SKIP] {len(df)} negatives already saved"); return

    pos_df = pd.read_csv(pos_path)

    # Count positives per taxon; determine how many negatives per taxon
    taxon_counts = pos_df["taxon_id"].value_counts()
    total_needed = min(max_negatives, len(pos_df) * 2)
    n_per_taxon  = max(1, total_needed // len(taxon_counts))

    # Per-taxon positive mean lengths for 20% length matching
    pos_len_by_taxon = pos_df.groupby("taxon_id")["sequence"].apply(
        lambda seqs: seqs.str.len().mean()
    ).to_dict()
    global_pos_len_mean = pos_df["sequence"].str.len().mean()

    all_negs = []
    print(f"Fetching housekeeping negatives across {len(taxon_counts)} taxa...")

    # Per-taxon positive sequences for per-positive length matching
    pos_seqs_by_taxon = pos_df.groupby("taxon_id")["sequence"].apply(list).to_dict()

    for taxon_id, n_pos in tqdm(taxon_counts.items(), desc="  Per-taxon negatives"):
        n_needed   = max(n_pos, n_per_taxon)
        exclude_ec = _get_moonlighting_ec_for_taxon(taxon_id)

        rows = fetch_housekeeping_for_taxon(taxon_id, n_needed, exclude_ec)
        fallback_level = "strain"

        if len(rows) < n_pos:
            # Real taxonomy fallback: try species level, then genus level via NCBI taxonomy
            for rank in ("species", "genus"):
                parent_id = _ncbi_parent_taxon(taxon_id, rank=rank)
                if parent_id and str(parent_id) != str(taxon_id):
                    broader = fetch_housekeeping_for_taxon(parent_id, n_needed * 2, exclude_ec)
                    rows = list({r["id"]: r for r in rows + broader}.values())
                    fallback_level = rank
                    if len(rows) >= n_pos:
                        break
                    time.sleep(0.5)

        # Per-positive 20% length matching: for each positive in this taxon,
        # accept negatives within ±20% of THAT positive's length.
        # Build a set of acceptable lengths from all positives in this taxon.
        pos_seqs = pos_seqs_by_taxon.get(taxon_id, [])
        pos_lens = [len(s) for s in pos_seqs] if pos_seqs else [global_pos_len_mean]

        def _passes_length(neg_len):
            return any(
                pl * 0.80 <= neg_len <= pl * 1.20 for pl in pos_lens
            )

        rows = [r for r in rows if _passes_length(len(r["sequence"]))]

        # Tag each row with fallback level for traceability
        for r in rows:
            r["fallback_level"] = fallback_level

        all_negs.extend(rows[:n_needed])

        if len(all_negs) >= total_needed:
            break

    neg_df = pd.DataFrame(all_negs).drop_duplicates(subset="sequence").reset_index(drop=True)
    neg_df = filter_standard_aa(neg_df)
    neg_df = neg_df[neg_df["sequence"].str.len().between(20, MAX_LEN)]
    # Ensure fallback_level column exists even if all rows were fetched at strain level
    if "fallback_level" not in neg_df.columns:
        neg_df["fallback_level"] = "strain"

    neg_df.to_csv(neg_path, index=False)
    fl_counts = neg_df["fallback_level"].value_counts().to_dict() if "fallback_level" in neg_df.columns else {}
    print(f"  {len(neg_df)} housekeeping negatives → {neg_path}")
    print(f"    Fallback levels: {fl_counts}")


# ── Step 3: Dedup, balance, split ─────────────────────────────────────────────

def step3(raw_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    pos_path = os.path.join(raw_dir, "positives.csv")
    neg_path = os.path.join(raw_dir, "negatives_raw.csv")

    for p in [pos_path, neg_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p} — run earlier steps first")

    pos_df = pd.read_csv(pos_path)[["id", "sequence", "label"]]
    neg_df = pd.read_csv(neg_path)[["id", "sequence", "label"]]
    print(f"Before dedup: {len(pos_df)} pos, {len(neg_df)} neg")

    combined = pd.concat([pos_df, neg_df], ignore_index=True)
    combined = run_cdhit(combined, identity=0.4)
    pos_df = combined[combined["label"] == 1].reset_index(drop=True)
    neg_df = combined[combined["label"] == 0].reset_index(drop=True)

    # Balance: keep imbalance up to 1:3 (virulence datasets are often imbalanced)
    n_pos = len(pos_df)
    if len(neg_df) > n_pos * 3:
        neg_df = neg_df.sample(n=n_pos * 3, random_state=42).reset_index(drop=True)
    print(f"After dedup: {len(pos_df)} pos, {len(neg_df)} neg "
          f"(ratio 1:{len(neg_df)/max(1,len(pos_df)):.1f})")

    df = pd.concat([pos_df, neg_df], ignore_index=True).sample(frac=1, random_state=42)
    df = mmseqs_cluster_split(df, seq_id=0.30)

    for name in ["train", "val", "test"]:
        df[df["split"] == name][["id", "sequence", "label"]].to_csv(
            os.path.join(out_dir, f"{name}.csv"), index=False
        )

    print(f"Splits written to {out_dir}/")
    for name in ["train", "val", "test"]:
        s = df[df["split"] == name]
        print(f"  {name}: {len(s)} total (pos={s['label'].sum()}, neg={(s['label']==0).sum()})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--raw-dir",       default="data/raw/d2")
    parser.add_argument("--output-dir",    default="data/splits/virulence")
    parser.add_argument("--max-negatives", type=int, default=10000)
    args = parser.parse_args()

    if args.step == 1: step1(args.raw_dir)
    elif args.step == 2: step2(args.raw_dir, args.max_negatives)
    elif args.step == 3: step3(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()
