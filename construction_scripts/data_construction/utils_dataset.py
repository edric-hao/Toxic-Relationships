"""
Shared utilities for dataset construction scripts (D1, D2, D3).

Provides:
  - uniprot_stream()          paginated UniProt REST API
  - run_cdhit()               CD-HIT wrapper
  - mmseqs_cluster_split()    MMseqs2 cluster-level train/val/test split
  - run_phobius()             Phobius TM topology prediction
"""

import os
import re
import time
import subprocess
import tempfile
import requests
import pandas as pd
import numpy as np
from tqdm import tqdm

UNIPROT_API = "https://rest.uniprot.org/uniprotkb/search"
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC  = set("AVLIMFWC")


# ── UniProt ───────────────────────────────────────────────────────────────────

def uniprot_stream(query, fields, batch_size=500, delay=0.3, desc=None):
    """
    Yield dicts (one per UniProt entry) from a paginated REST API query.
    Field names come from the TSV header row.
    """
    url    = UNIPROT_API
    params = {"query": query, "format": "tsv", "fields": fields, "size": batch_size}
    header = None

    with tqdm(desc=desc or f"UniProt: {query[:60]}") as pbar:
        while url:
            for attempt in range(5):
                try:
                    resp = requests.get(url, params=params, timeout=90)
                    resp.raise_for_status()
                    break
                except Exception as e:
                    wait = 20 * (attempt + 1)
                    print(f"\n  Retry {attempt+1}/5 after {wait}s ({e})")
                    time.sleep(wait)
            else:
                raise RuntimeError("UniProt request failed after 5 retries")

            lines = resp.text.strip().split("\n")
            if not lines or (len(lines) == 1 and not lines[0].strip()):
                break

            if header is None:
                header = lines[0].split("\t")
                data_lines = lines[1:]
            else:
                data_lines = lines[1:]  # skip repeated header on subsequent pages

            for line in data_lines:
                if not line.strip():
                    continue
                row = dict(zip(header, line.split("\t")))
                yield row
                pbar.update(1)

            link = resp.headers.get("Link", "")
            m = re.search(r"<([^>]+)>;\s*rel=\"next\"", link)
            url    = m.group(1) if m else None
            params = None
            time.sleep(delay)


def uniprot_fetch(query, fields, max_results=None, **kwargs):
    """Collect uniprot_stream into a DataFrame."""
    rows = []
    for row in uniprot_stream(query, fields, **kwargs):
        rows.append(row)
        if max_results and len(rows) >= max_results:
            break
    return pd.DataFrame(rows)


# ── Sequence quality ──────────────────────────────────────────────────────────

def filter_standard_aa(df, col="sequence"):
    mask = df[col].apply(lambda s: bool(s) and set(s).issubset(STANDARD_AA))
    return df[mask].reset_index(drop=True)


def hydrophobic_fraction(seq):
    return sum(aa in HYDROPHOBIC for aa in seq) / len(seq) if seq else 0.0


# ── Phobius ───────────────────────────────────────────────────────────────────

def _phobius_path():
    """Return full path to phobius.pl, or None if not found."""
    candidates = [
        "/usr/local/bin/phobius.pl",
        "/usr/local/share/phobius/phobius.pl",
        os.path.expanduser("~/phobius/phobius.pl"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    try:
        r = subprocess.run(["which", "phobius.pl"], capture_output=True, timeout=5, text=True)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def phobius_available():
    return _phobius_path() is not None


_KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,
       'G':-0.4,'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,
       'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}

def kd_tm_count(sequence, window=19, threshold=1.6):
    """Kyte-Doolittle sliding-window TM helix counter. Fallback when Phobius unavailable."""
    seq = str(sequence).upper()
    if len(seq) < window:
        return 0
    in_tm, count = False, 0
    for i in range(len(seq) - window + 1):
        score = sum(_KD.get(aa, 0) for aa in seq[i:i+window]) / window
        if score >= threshold:
            if not in_tm:
                count += 1
                in_tm = True
        else:
            in_tm = False
    return count


def run_phobius(df, id_col="id", seq_col="sequence", batch_size=200, allow_kd_fallback=False):
    """
    Run Phobius on sequences in df. Returns df with new columns:
      phobius_tm   int   number of TM segments
      phobius_sp   bool  signal peptide predicted
    Falls back to Kyte-Doolittle TM counter if Phobius is unavailable or
    its internal HMM step fails (e.g. 32-bit decodeanhmm on AL2023).
    """
    phob = _phobius_path()
    if phob is None:
        if not allow_kd_fallback:
            raise RuntimeError("Phobius not found; refusing to silently substitute the Kyte-Doolittle heuristic "
                               "(pass allow_kd_fallback=True and report it in the paper if that is intended)")
        print("  Phobius not found — using Kyte-Doolittle TM counter (tm_method=kd)")
        df = df.copy()
        df["phobius_tm"] = df[seq_col].apply(kd_tm_count)
        df["phobius_sp"] = False
        df["tm_method"] = "kd"
        return df

    results = {}

    _STD_AA = set("ACDEFGHIKLMNPQRSTVWY")
    batches = [df.iloc[i:i+batch_size] for i in range(0, len(df), batch_size)]
    for batch in tqdm(batches, desc="  Phobius TM prediction"):
        # Phobius rejects any batch containing non-standard amino acids
        valid = batch[batch[seq_col].apply(
            lambda s: bool(s) and set(str(s).upper()).issubset(_STD_AA)
        )]
        if valid.empty:
            continue
        with tempfile.NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as fa:
            for _, row in valid.iterrows():
                # Phobius has a 1000-char ID limit; truncate safely
                safe_id = f"r{_}"  # row index: unique, no truncation collisions
                fa.write(f">{safe_id}\n{row[seq_col]}\n")
            fa_path = fa.name

        try:
            with open(fa_path, "r") as stdin_file:
                proc = subprocess.run(
                    ["perl", phob, "-short"],
                    stdin=stdin_file,
                    capture_output=True, text=True, timeout=600,
                )
            if proc.returncode != 0:
                # Phobius internal step failed (e.g. 32-bit decodeanhmm on AL2023).
                # Fall through to KD fallback below.
                break

            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line or line.startswith("ID") or line.startswith("//"):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                pid, tm_str, sp_str = parts[0], parts[1], parts[2]
                results[pid] = {
                    "phobius_tm": int(tm_str) if tm_str.isdigit() else 0,
                    "phobius_sp": sp_str == "Y",
                }
        finally:
            os.unlink(fa_path)

    # If Phobius produced no results, fall back to KD counter
    if not results:
        if not allow_kd_fallback:
            raise RuntimeError("Phobius produced no output (HMM step failed?); refusing to silently fall back to "
                               "the Kyte-Doolittle heuristic")
        df = df.copy()
        df["phobius_tm"] = df[seq_col].apply(kd_tm_count)
        df["phobius_sp"] = False
        df["tm_method"] = "kd"
        return df

    # Map results back using safe IDs
    df = df.copy()
    safe_ids = pd.Series([f"r{i}" for i in df.index], index=df.index)
    df["phobius_tm"] = safe_ids.map(lambda x: results.get(x, {}).get("phobius_tm", np.nan))
    df["phobius_sp"] = safe_ids.map(lambda x: results.get(x, {}).get("phobius_sp", False))
    df["tm_method"] = "phobius"
    return df


# ── CD-HIT ────────────────────────────────────────────────────────────────────

def run_cdhit(df, identity=0.4, id_col="id", seq_col="sequence", threads=4, memory_mb=4000):
    """
    Deduplicate sequences with CD-HIT. Falls back to exact dedup if not installed.
    Returns filtered df.
    """
    before = len(df)
    df = df.drop_duplicates(subset=seq_col).reset_index(drop=True)
    if not df[id_col].is_unique:
        raise ValueError("ids must be unique before clustering")

    # n word length: 2 for threshold < 0.5
    n_word = 2 if identity < 0.5 else (3 if identity < 0.6 else (4 if identity < 0.7 else 5))

    with tempfile.TemporaryDirectory() as tmp:
        in_fa  = os.path.join(tmp, "in.fasta")
        out_fa = os.path.join(tmp, "out.fasta")

        with open(in_fa, "w") as f:
            for i, row in zip(df.index, df.to_dict("records")):
                f.write(f">r{i}\n{row[seq_col]}\n")

        try:
            r = subprocess.run(
                ["cd-hit", "-i", in_fa, "-o", out_fa,
                 "-c", str(identity), "-n", str(n_word),
                 "-M", str(memory_mb), "-T", str(threads), "-d", "0"],
                capture_output=True, text=True, timeout=600,
            )
            if r.returncode != 0:
                raise RuntimeError(r.stderr[:200])

            kept = set()
            with open(out_fa) as f:
                for line in f:
                    if line.startswith(">"):
                        kept.add(line[1:].strip().split()[0])

            df = df[[f"r{i}" in kept for i in df.index]].reset_index(drop=True)
            print(f"  CD-HIT {identity*100:.0f}%: {before} → {len(df)}")

        except FileNotFoundError:
            raise RuntimeError("cd-hit not found (bash scripts/install_biotools.sh); exact-dedup-only would leave "
                               "near-duplicates in the data")

    return df


# ── MMseqs2 cluster-level split ───────────────────────────────────────────────

def mmseqs_cluster_split(df, seq_id=0.30, train=0.70, val=0.15, test=0.15,
                         id_col="id", seq_col="sequence", label_col="label", threads=4):
    """
    Cluster sequences with MMseqs2 easy-cluster at seq_id identity.
    Assign whole clusters to train/val/test using greedy bin-packing
    (ensures no sequence-level leakage between splits).
    Returns df with a 'split' column added.
    """
    assert abs(train + val + test - 1.0) < 1e-6

    with tempfile.TemporaryDirectory() as tmp:
        in_fa   = os.path.join(tmp, "seqs.fasta")
        out_pre = os.path.join(tmp, "clust")
        tmp_dir = os.path.join(tmp, "mmseqs_tmp")
        os.makedirs(tmp_dir)

        df = df.reset_index(drop=True)
        safe_ids = pd.Series([f"r{i}" for i in df.index], index=df.index)  # unique, no truncation collisions

        with open(in_fa, "w") as f:
            for sid, seq in zip(safe_ids, df[seq_col]):
                f.write(f">{sid}\n{seq}\n")

        try:
            subprocess.run(
                ["mmseqs", "easy-cluster", in_fa, out_pre, tmp_dir,
                 "--min-seq-id", str(seq_id),
                 "--cov-mode", "1", "-c", "0.8",
                 "--threads", str(threads),
                 "-v", "1"],
                capture_output=True, check=True, timeout=1800,
            )
        except FileNotFoundError:
            raise RuntimeError(
                "MMseqs2 not found. Install with:\n"
                "  bash scripts/install_biotools.sh\n"
                "A stratified random fallback is NOT used because it would leak near-duplicate "
                "sequences across splits without any warning."
            )
        except subprocess.CalledProcessError as e:
            stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
            raise RuntimeError(
                f"MMseqs2 easy-cluster failed (exit {e.returncode}).\n{stderr[:500]}"
            )

        # Parse cluster TSV: rep_id \t member_id
        clust_file = out_pre + "_cluster.tsv"
        cluster_map = {}  # member_id → rep_id
        with open(clust_file) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    cluster_map[parts[1]] = parts[0]

        # Group by cluster representative
        from collections import defaultdict
        clusters = defaultdict(list)
        for sid in safe_ids:
            rep = cluster_map.get(sid, sid)
            clusters[rep].append(sid)

        # Label-balanced greedy bin-packing: assign clusters to splits while
        # maintaining the global positive fraction in each split.
        n_total     = len(df)
        safe_to_label = dict(zip(safe_ids, df[label_col])) if label_col in df.columns else {}
        n_pos_total = sum(1 for v in safe_to_label.values() if v == 1)

        total_targets = {"train": train * n_total, "val": val * n_total, "test": test * n_total}
        pos_targets   = {"train": train * n_pos_total, "val": val * n_pos_total, "test": test * n_pos_total}
        total_counts  = {"train": 0, "val": 0, "test": 0}
        pos_counts    = {"train": 0, "val": 0, "test": 0}
        sid_split = {}

        cluster_pos = {
            rep: sum(1 for sid in members if safe_to_label.get(sid, 0) == 1)
            for rep, members in clusters.items()
        }

        for rep, members in sorted(clusters.items(), key=lambda x: -len(x[1])):
            n_pos_cluster = cluster_pos[rep]

            def split_score(s, _npos=n_pos_cluster):
                total_gap = total_targets[s] - total_counts[s]
                pos_gap   = pos_targets[s]   - pos_counts[s]
                # Pull toward the split that needs more of this cluster's label type.
                # Weighted sum so label balance is considered even when total gaps differ.
                label_pull = pos_gap if _npos > 0 else -pos_gap
                return total_gap + 0.5 * label_pull

            split = max(total_targets, key=split_score)
            for sid in members:
                sid_split[sid] = split
            total_counts[split] += len(members)
            pos_counts[split]   += n_pos_cluster

        counts = total_counts

        df = df.copy()
        df["split"] = safe_ids.map(sid_split)
        if df["split"].isna().any():
            raise RuntimeError("some sequences were not assigned to a split")
        print(f"  MMseqs2 cluster split: "
              f"train={counts['train']}, val={counts['val']}, test={counts['test']}")
        return df
