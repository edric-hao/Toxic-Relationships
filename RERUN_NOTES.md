# Rerun notes (D4 and C1 rebuild)

All numbers are in PAPER_TABLES.md, generated from the JSON files under analysis_code/results/ (script: paper_tables/make_markdown.py).
LaTeX table bodies for the same numbers are in paper_tables/out/*.tex (script: paper_tables/make_tables.py).

## D4 REBUILD (what happened and what changed)
* Problem found: 86 of the 918 D4 positives (9.4%) carry the UniProt keyword Toxin (KW-0800, 54 positives) or Virulence (KW-0843, 32 positives), while D4 negatives had been filtered for these keywords.
  The paper's sentence about keyword exclusion therefore now applies to positives AND negatives of D4.
* Fix: the 86 positives were removed (train 65, val 9, test 12) and D4 was re-split by mmseqs2 clusters (30% identity, coverage 0.5, cov-mode 1, seed 0, 70/15/15 by cluster).
  New D4 = 1812 sequences (832 positives, 980 negatives): train 1269 (583 pos), val 272 (125 pos), test 271 (124 pos); about 45.9% positive in every split. 
  Files: data/splits/signal_peptide, data/d4_cleaning (list of removed ids with their keywords, report.json, resplit_report.json, original split in original_signal_peptide/).
* C1 (c_sp_masked, D4 with the first 40 residues removed) is built from D4, so it was rebuilt: train 1229, val 262, test 262.
* Recomputed on the new D4 / C1: probes at all layers, direction geometry, signed transfer, shortcut baselines, D4 fine-tunes with 5 seeds (seed 42 and seeds 1 to 4), rank-1 ablation, homology audits, fine-tuned ablation models.
* NOT recomputed (unchanged): D1, D2, D3 data and their fine-tunes and seeds; C2 to C5 data; D5 (it only uses D1 models).

## RESULTS OF THE REBUILD (see PAPER_TABLES.md for every number)
* Conclusions did not change. D4 and C1 got somewhat harder, which is what removing toxin-like positives should do.
* Mass-mean probe test AUROC on D4 (8M / 35M / 150M / 650M): 0.973 / 0.971 / 0.993 / 0.982. LR 0.997 / 0.995 / 0.998 / 0.999.
  C1: 0.886 / 0.907 / 0.946 / 0.967.
* Fine-tuned D4 AUROC is 1.000 at every size (SD at most 0.0003 over 5 seeds).
* D4 baselines on the new test set (test AUROC): length 0.444, composition 0.835, first 30 residues 0.973, dipeptide 0.858. C1: length 0.521, composition 0.777, first 30 residues 0.730, dipeptide 0.812. D4 and C1 are exceptions to the composition rule below: composition is well below the PLM probe there.
* Geometry: no shared harm direction at any size, with two exceptions that must be stated. (1) The LR variant at 8M has 1 of 6 layers with p<=0.05 (layer 1, p = 0.012, the smallest p the exact test can give with 84 triples); it does not appear at 35M, 150M or 650M and is uncorrected over variants x layers. (2) The nuisance-residualized variant at 650M has 4 of 33 layers with p<=0.05 (min p = 0.024 at L9), exploratory and uncorrected. All other layers and variants have p >= 0.07.
* Transfer: no harm->harm pair survives Holm at any size. The surviving pairs (Holm p<0.05, all at the Holm floor 0.036) are only the secretion ones: D4->C1 and C1->D4 at 8M, 35M and 150M, C1->C2 at 150M, and only C1->D4 at 650M.
* Rank-1 ablation (reduced protocol, all four sizes): mean own-direction drop 0.0027 / 0.0021 / 0.0008 / 0.0015 (8M / 35M / 150M / 650M), maximum single drop 0.019, 0 of 36 cells above 0.02 at every size.
* Baselines: amino-acid composition is within about 0.05 AUROC of the PLM probe on D2, D3, C2, C3; D1 remains the exception. Check section 5 for exact values.

## DATA CHECKS
* CAPTP-derived negatives were checked against reviewed UniProt (identity >= 90% and coverage >= 90% of the query; keyword match is on the exact names Toxin and Virulence).
  C5 (c_hormone) negatives: 205 checked, 157 matched, 48 unmatched, 0 matched with Toxin or Virulence. An unmatched row is unknown, not clean.
  All D3 negatives: 5375 checked, 4561 matched, 814 unmatched, 17 matched with Toxin or Virulence (3 in test, 14 in train, 0 in val); all 17 are 100% identical to the UniProt entry.
  Files: analysis_code/results/captp_check and analysis_code/results/captp_check_d3 (hits.csv has the accession, identity, coverage and keywords of every match).
  D3 is the official CAPTP split and was NOT changed. Sensitivity (PAPER_TABLES.md section 9): removing those 17 rows changes D3 test AUROC by at most 0.002 at every size (8M to 650M), for both MM and LR.
  Suggested sentence: "Removing the 17 D3 negatives annotated Toxin or Virulence (3 test, 14 train) changes test AUROC by at most 0.002 at every size, so we keep the official split."
* The check matches the exact keyword names Toxin and Virulence (not the substring), so proteins annotated only "Toxin-antitoxin system" are not flagged.

## HOMOLOGY AUDIT (mmseqs build 4029ec619fdec51d29bfb43fe3b0a7ec8a74897c)
* Test sequences with a 30% identity / 0.5 coverage hit in train or val (mmseqs, within dataset): D1 5 of 99, D2 18 of 274, D3 662 of 1126 (58.8%), D4 1 of 271.
* Cross-pair exclusion counts are in analysis_code/results/analysis/leakage/leakage_report.json (and leakage_rederived/leakage_report.json) and the n_eval / excluded columns of the transfer table).
* The k-mer audit (analysis_code/results/analysis/leakage_kmer) is a second, independent check.

## SETTINGS (state them in the methods)
* All four model sizes use the same light settings: geometry n_boot=50, stats n_boot=300, pairwise-cosine null draws 3000,
  signed-transfer null permutations 2000 (capped in code: min(n_null, 2000)); Holm floor for transfer = 72/2001 = 0.036.
* Layer chosen by mass-mean validation AUROC only; LR and MLP use that layer. Cluster bootstrap uses 5-mer union-find groups, not mmseqs clusters.
* Causal protocol: unit mass-mean direction projected out of every token at the output of one encoder block (two-thirds depth: 8M L4, 35M L8, 150M L20, 650M L22),
  10 null draws (random and label-permuted), no MLM check, effect sizes only (p floor 0.09, so no p-values).
* The homology-aware CLS pass was not run for all sizes; report mean pooling for the main tables.
* D5 uses retrained D1 fine-tunes.

## NEVER RUN (state as limitations)
* ESM-2 pretraining-contamination search (needs about 300 GB disk, UniRef50 2021_04).
* Sparse autoencoders.
* Truly novelty-filtered D5 (D5 is reframed as a composition-sensitivity test).
* D5 and the D1 to D3 fine-tunes were not rerun in the rebuild (they do not depend on D4).

## REPRODUCING
* analysis_code/RERUN_README.md and scripts/run_rerun.sh redo everything that depends on D4 (about one day on one A10G for all four sizes).
* Needs mmseqs2 build 4029ec619fdec51d29bfb43fe3b0a7ec8a74897c (see build_reports/mmseqs_version_d4_rerun.txt) and the environment files in environment/.
* make_tables.py and make_markdown.py read D5 from analysis_code/results/analysis/dataset5.
* analysis_code/logs_d4_rerun has the logs of the rerun.

## CAVEATS ON THE FINDINGS
* Geometry: the residualized 650M alignment is exploratory (4 variants x layers, uncorrected).
* Transfer: Holm floor 0.036 (2000 null permutations, 72 pairs): significant pairs cannot be ranked against each other.
* c_hormone has only 71 test sequences (wide CIs).
* The 48 unmatched C5 and 814 unmatched D3 negatives could not be checked against UniProt.
