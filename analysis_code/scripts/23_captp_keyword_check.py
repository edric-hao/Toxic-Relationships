#!/usr/bin/env python3
"""
Toxin/Virulence keyword check for the CAPTP-derived rows (ids captp_*), which carry no UniProt accession.
Rows checked: the label-0 rows of data/splits_ctrl/c_hormone (C5 negatives reused from D3). --all-d3-negatives checks every D3 negative.
Method: stream reviewed UniProtKB (Swiss-Prot) sequences with their keywords from the UniProt REST API, map each row to its
best Swiss-Prot hit with MMseqs2 (identity >= 0.9, coverage >= 0.9 of the query), and report rows whose hit carries
KW-0800 (Toxin) or KW-0843 (Virulence). Rows without a hit are reported as unmatched. Needs network access and mmseqs.
Output: results/captp_check/{summary.json,hits.csv}
"""
import argparse, io, json, os, subprocess, tempfile
import pandas as pd, requests

ap = argparse.ArgumentParser()
ap.add_argument("--all-d3-negatives", action="store_true")
ap.add_argument("--out", default="results/captp_check")
ap.add_argument("--min-id", default="0.9")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

rows = []
src = [("data/splits_ctrl", "c_hormone")] + ([("data/splits", "peptide_tox")] if a.all_d3_negatives else [])
for d, t in src:
    for sp in ("train", "val", "test"):
        df = pd.read_csv(f"{d}/{t}/{sp}.csv")
        df = df[df["id"].astype(str).str.startswith("captp") & (df["label"] == 0)]
        rows += [(r.id, r.sequence, t, sp) for r in df.itertuples()]
q = pd.DataFrame(rows, columns=["id", "sequence", "task", "split"]).drop_duplicates("id")
print("rows to check:", len(q))

url = "https://rest.uniprot.org/uniprotkb/stream"
r = requests.get(url, params={"query": "reviewed:true", "format": "tsv", "fields": "accession,keyword,sequence"}, timeout=600)
r.raise_for_status()
ref = pd.read_csv(io.StringIO(r.text), sep="\t")
print("Swiss-Prot entries:", len(ref))
ref.columns = ["acc", "kw", "seq"]
with tempfile.TemporaryDirectory() as tmp:
    for name, df, col in (("q", q, "id"), ("t", ref, "acc")):
        with open(f"{tmp}/{name}.fa", "w") as f:
            for i, s in zip(df[col], df["seq" if name == "t" else "sequence"]):
                f.write(f">{i}\n{s}\n")
    subprocess.run(["mmseqs", "easy-search", f"{tmp}/q.fa", f"{tmp}/t.fa", f"{tmp}/hits.tsv", f"{tmp}/w",
                    "--min-seq-id", a.min_id, "-c", "0.9", "--cov-mode", "2", "--format-output", "query,target,pident,qcov",
                    "-e", "1e-3", "--max-seqs", "20"], check=True, stdout=subprocess.DEVNULL)
    h = pd.read_csv(f"{tmp}/hits.tsv", sep="\t", names=["id", "acc", "pident", "qcov"])
h = h.sort_values(["id", "pident"], ascending=[True, False]).drop_duplicates("id")
h = h.merge(ref[["acc", "kw"]], on="acc", how="left").merge(q[["id", "task", "split"]], on="id")
h["toxin_or_virulence"] = h["kw"].fillna("").apply(lambda s: bool({"Toxin", "Virulence"} & set(s.split(";"))))  # exact keyword names; "Toxin-antitoxin system" must not match
h.to_csv(f"{a.out}/hits.csv", index=False)
s = {"checked": len(q), "matched": int(len(h)), "unmatched": int(len(q) - len(h)), "flagged_toxin_or_virulence": int(h["toxin_or_virulence"].sum())}
json.dump(s, open(f"{a.out}/summary.json", "w"), indent=2)
print(s)
