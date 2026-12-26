# Analysis code

Scripts for the analyses reported in the paper. Run from `analysis_code/` after `pip install -r requirements.txt` and `bash scripts/install_biotools.sh` (MMseqs2 and BLAST+). The frozen splits are in `data` and are checked by `scripts/verify_data.py`.

| Script | Purpose |
|---|---|
| `00_harmonize_length_policy.py` | Applies the 1022-residue and standard-residue policy to the splits |
| `16_build_controls.py` | Builds the matched controls C1 to C5 |
| `20_resplit_d3_homology.py` | Builds the homology-aware D3h split |
| `02_extract_embeddings.py` | Mean-pooled hidden states at every layer |
| `03_linear_probe.py` | Mass-mean and logistic-regression probes per layer |
| `04_finetune_esm2.py` | Fine-tuning of the classifiers (seed 42 and seeds 1 to 4 through `run_multiseed.sh`) |
| `17_direction_geometry.py` | Direction estimators, cosine summaries and the harm-triple permutation test |
| `18_probe_stats.py` | Probe intervals, signed zero-shot transfer with the permutation null, Holm and BH |
| `19_baselines.py`, `11_shortcut_baselines.py` | Length, composition, first-30 and dipeptide baselines, identity-stratified |
| `08_blast_vs_plm.py`, `annotate_d3_blast.py` | Nearest-neighbour BLAST baseline on D3 |
| `12_cross_dataset_leakage.py` | MMseqs2 and 5-mer homology audits |
| `01_build_dataset5_proteinmpnn.py`, `eval_dataset5.py`, `d5_helpers.py` | D5 design set and its evaluation with shuffled controls |
| `21_rank_one_ablation.py` | Rank-one ablation (one layer at two-thirds depth, 10 null draws) |
| `22_clean_d4_positives.py`, `24_resplit_d4.py` | Removal of toxin and virulence keyword positives from D4 and its cluster-level re-split |
| `23_captp_keyword_check.py`, `25_d3_keyword_sensitivity.py` | UniProt keyword check of CAPTP-derived negatives and its effect on D3 |
| `14_seed_variance.py` | Mean and standard deviation over five fine-tuning seeds |

`run_rerun.sh` redoes every D4- and C1-dependent stage (see `RERUN_README.md`). `run_pipeline.sh` chains the stages (`STAGES="build embed analyse seeds finetune d5 causal"`, resumable). Shared code is in `plm_common.py`, `embed_utils.py` and `stats_common.py`.

## Tests
```
python -m unittest discover -s tests -p test_core.py
python -m unittest discover -s tests -p test_analysis.py
python tests/torch_smoke.py
```
`torch_smoke.py` needs a GPU environment with torch and transformers installed.
