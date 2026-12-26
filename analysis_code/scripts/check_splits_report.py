"""Print the clustering method and split sizes of the rebuilt control datasets; fail if the k-mer fallback was used."""
import json
import sys

r = json.load(open("data/provenance/controls_report.json"))
bad = False
for t, v in r.items():
    print(f"{t:14s} {v['clustering']:<32s}", {s: (v[s]["n"], v[s]["pos"]) for s in ("train", "val", "test")})
    bad |= "fallback" in v["clustering"]
d3 = json.load(open("data/splits_ctrl/peptide_tox_hom/info.json"))
print("peptide_tox_hom", d3["clustering"], {s: (d3[s]["n"], d3[s]["pos"]) for s in ("train", "val", "test")})
bad |= "mmseqs" not in d3["clustering"]
if bad:
    sys.exit("ERROR: a k-mer fallback was used - mmseqs is not on PATH (export PATH=$HOME/bin:$PATH) ")
