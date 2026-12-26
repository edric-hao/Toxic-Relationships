# Rerun of the D4-dependent analyses

D4 (signal peptide) and C1 (SP-trim) were rebuilt after removing the 86 D4 positives that carry the UniProt keywords Toxin (KW-0800) or Virulence (KW-0843). The released splits, results and tables in this repository are the outputs of that rebuilt pipeline. This file lists what depends on D4 and C1 and how to regenerate it.

## Data
* `data/splits/signal_peptide/*.csv` (D4): 1812 sequences (832 positives, 980 negatives), split 70/15/15 by MMseqs2 clusters at 30% identity (`scripts/24_resplit_d4.py`). Sizes 1269 / 272 / 271. The 86 removed sequences are listed in `data/d4_cleaning/flagged_positives.csv` (`scripts/22_clean_d4_positives.py`). Reports: `data/d4_cleaning/report.json` and `resplit_report.json`.
* `data/splits_ctrl/c_sp_masked` (C1): D4 with the first 40 residues removed, rebuilt by `scripts/16_build_controls.py --tasks c_sp_masked`. Sizes 1229 / 262 / 262.
* CAPTP-derived negatives (C5 and D3) are checked against reviewed UniProt keywords by `scripts/23_captp_keyword_check.py`. Results are in `results/captp_check` and `results/captp_check_d3`. `scripts/25_d3_keyword_sensitivity.py` reports the effect of the 17 flagged D3 negatives.

## What depends on D4 and C1
| Step | Reason |
|---|---|
| Homology audits (`12_cross_dataset_leakage.py`, MMseqs2 and 5-mer) | D4 and C1 are in the audited set |
| Embeddings and probes for all tasks and sizes | geometry and transfer read every task |
| Geometry, transfer, baselines (`17`, `18`, `19`, D3 and D3h) | the harm-triple permutation test ranks the harm triple against all 84 triples of the nine tasks, and the transfer matrix has 72 pairs |
| D4 fine-tuning, seed 42 and seeds 1 to 4 | D4 test and training sets |
| Ablation models (D1 to D4, C2, C4) and rank-one ablation (`21`) | the ablation grid includes D4 |
| `paper_tables/make_tables.py` | regenerates every table from the JSON files |

D5 uses only D1 models and the D1 to D3 and C2 to C5 data are unchanged, so these were not part of the rerun.

## How to run
Instance: one GPU with at least 24 GB, 16 vCPUs or more, 128 GB RAM or more, network access.
```
cd analysis_code
pip install -r requirements.txt
python -m unittest discover -s tests -p test_core.py
bash scripts/run_rerun.sh 2>&1 | tee logs/rerun.log
```
Small sizes first: `MODELS="esm2_8m esm2_35m" bash scripts/run_rerun.sh`, then the full list. Every step skips when its output exists, so the script can be restarted. Outputs that depend on D4 or C1 are moved (not deleted) to `stale_before_d4_cleaning/`.
The MMseqs2 build used is recorded in `../build_reports/mmseqs_version_d4_rerun.txt`. Package versions are in `../environment/`.

Time: about 11 hours for the analysis stage and about 3 hours for the 650M fine-tune and ablation stage on a 24 GB GPU. The 650M fine-tune can hit out-of-memory warnings. Settings are batch 4 with 8 accumulation steps and gradient checkpointing. If a step fails, rerun it.

## Notes
* Fine-tuning is not bit-for-bit reproducible, so ablation rows for D1 to D3 can shift slightly between runs.
* C1 is split by clustering, so its test set is not D4's test set minus the trimmed rows.
* Logs of the run that produced the released results are in `logs_d4_rerun/`.
