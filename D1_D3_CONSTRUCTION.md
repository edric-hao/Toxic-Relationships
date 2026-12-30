# D1-D3 dataset construction, read from the builder scripts and build reports
Sources: construction_scripts/ (copy of unireps-plm-harm/plm_harm/data_construction), build_reports/ (data/raw/d1, d2 build_stats.json,
provenance, MANIFEST.sha256). Nothing below is from memory.

## Which script version built the data
* Raw pools and build reports are dated 2026-10-07; the data_construction copies 10-10 (a later copy).
* D1 and D2: the two copies differ ONLY in the usage strings in the header (script path). The logic is identical.
* D3: the copies differ in logic. The newer copy (a) drops training sequences with conflicting labels and de-duplicates the official train file, and
  (b) no longer stores the BLAST-stratification columns (they moved to scripts/annotate_d3_blast.py).
  RESOLVED: the official CAPTP train_data.txt has 6387 rows, 6387 unique sequences, 0 conflicting labels, and the final train + val = 6387,
  so step (a) removes nothing and both versions give identical data. The final test.csv has columns id,sequence,label,in_test2 (no identity_bin),
  which also matches the newer script. Describe the newer script.

## D1 pore-forming toxins (data_construction/01_build_dataset1_pft.py)
* Positives: TCDB superfamily 1.C (alpha-type channels / pore-forming toxins), downloaded from tcdb.org, filtered for quality (fragment and computational-annotation
  headers removed), 20 to 1022 residues. Subfamily label = 1.C.n.
* Negatives pool: reviewed UniProt, keyword KW-0812 (Transmembrane), excluding KW-0800 (toxin), KW-0813 (transport), KW-0929 (antimicrobial), KW-0843 (virulence) and the Pfam
  families PF00230 (aquaporins), PF01032, PF01645; any protein already in TCDB (any class) removed; 20 to 1022 residues.
* Transmembrane prediction: the script CALLS Phobius, but build_stats.json records `"tm_predictor": "kyte_doolittle_fallback"`. The data were built with the
  Kyte-Doolittle sliding-window fallback, NOT Phobius. The paper's methods must say so if they name Phobius or DeepTMHMM.
* Negatives kept within +-1 SD of the positives' hydrophobic fraction, then matched per positive by TM-segment count (off-by-one allowed: 288 pairs) and length (+-15%;
  relaxation to 25% disabled, 0 pairs relaxed).
* Counts: 793 positives with a TM prediction -> 660 matched pairs, 133 positives dropped as unmatched.
* Dedup: CD-HIT 40% (joint), then mmseqs2 30% cluster-level 70/15/15 split. Final: train 524, val 102, test 99 (725 sequences).
* 54 training rows shared a TCDB id with a different sequence; later ones got the suffix #dupN (length_policy_report.json).

## D2 virulence factors (01_build_dataset2_virulence.py)
* Positives: reviewed UniProt KW-0843 (virulence): 3681 positives.
* Negatives: per-taxon housekeeping proteins from the same organisms (ribosomal KW-0689, DNA repair KW-0234, or has an EC number), excluding KW-0800, KW-0813, KW-0929, KW-0843;
  per-positive length matching (+-20%); fallback strain -> species -> genus when the strain pool is too small.
* Counts: 2962 positives matched, 719 unmatched; fallback levels strain 2584, genus 261, species 117; negative categories: metabolic enzyme 2572, ribosomal/DNA repair 323, both 67.
  Pool cap 4000 per taxon (12 taxa hit the cap). Moonlighting exclusion (Streptococcus genus, taxon 1301, glycolytic EC 1.2.1.12 and 4.2.1.11): 76 negatives removed.
* Dedup CD-HIT 40% (joint), mmseqs2 30% cluster-level 70/15/15. Final: train 1382, val 272, test 274 (1928 sequences).

## D3 peptide toxicity (01_build_dataset3_captp.py)
* Source: the official CAPTP benchmark (github.com/jiaoshihu/CAPTP): train_data.txt, test1.txt (the test set), test2.txt (a subset of test1, kept as the flag `in_test2`).
* The official train/test split is kept. Validation = a stratified random 10% of the official train file. CAPTP train is homologous by construction, so validation AUROC is optimistic;
  it is used for layer and early-stopping selection only.
* Final: train 5748, val 639, test 1126; 28.5% positive in every split.

## D4 signal peptide (control)
* The original builder of the D4 source table is not part of this repository. The released splits (analysis_code/data/splits/signal_peptide) are the frozen D4, and the cleaning and re-split steps are scripts 22 and 24.
* What the final splits show (UniProt REST lookup of the D4 accession IDs, d4_taxonomy.csv, which lists the 1812 sequences of the current D4):
  - every entry is a reviewed UniProt (Swiss-Prot) entry;
  - 100% Eukaryota (980 negatives, 832 positives): there are NO bacterial or archaeal sequences in either class;
  - label 1 coincides exactly with a UniProt "Signal peptide" feature (832 / 832 positives have one, 0 / 980 negatives do).
* Sizes: train 1269, val 272, test 271 (70/15/15 by MMseqs2 30% identity clusters). 86 positives annotated with the UniProt keywords Toxin (KW-0800) or Virulence (KW-0843) are excluded (data/d4_cleaning). Before these counts, 99 train sequences over 1022 residues and 9 with non-standard residues were dropped (length_policy_report.json).
* So D4 is a eukaryotic Swiss-Prot control, taxonomically different from the bacterial D1 and D2. Say "entirely eukaryotic", not "mostly".

## Not recoverable from the files
* D4: the origin and clustering of the original source table (the identifier column suggests UniProt).
* The CD-HIT / mmseqs2 cluster counts at each step, and the TCDB quality-filter header list (in the script, not summarized here).
* Not a UniProt query for D1 positives: they come from the TCDB flat file.
