# Toxic Relationships: code and results

Code, frozen splits and result files for "Toxic Relationships: Probing Toxicity-Associated Representations in Protein Language Models" (ESM-2 8M, 35M, 150M, 650M).

## Layout
| Folder | Contents |
|---|---|
| `analysis_code/` | Pipeline scripts, tests and run instructions (`analysis_code/README.md`) |
| `analysis_code/data/splits`, `analysis_code/data/splits_ctrl` | Frozen train/validation/test splits for D1 to D4, D3h and C1 to C5 |
| `analysis_code/data/provenance` | Length policy report, 5-mer homology audit, control construction report |
| `construction_scripts/`, `D1_D3_CONSTRUCTION.md`, `d4_taxonomy.csv`, `build_reports/` | Dataset builders (they query live UniProt and TCDB) and construction records |
| `SPLITS_TABLE.md` | Split sizes for every task |
| `RERUN_NOTES.md`, `PAPER_TABLES.md` | Summary of the D4 and C1 rebuild and every table of the paper in readable form |
| `analysis_code/data/d4_cleaning/` | The 86 removed D4 positives (UniProt Toxin or Virulence keywords) and the cleaning and re-split reports |
| `environment/` | Package versions of the environments used |
| `leakage_rederived/` | MMseqs2 30% identity leakage audit (mmseqs commit in `mmseqs_version.txt`) |
| `d5_construction/` | Construction record for the ProteinMPNN design set (aggregate reports and BLAST tables, no sequences) |
| `analysis_code/results/analysis/` | Probe, geometry, transfer, baseline, D5 and ablation results (JSON) |
| `analysis_code/results/<model>/<task>` | Seed-42 fine-tuning results |
| `analysis_code/results_seed1` to `results_seed4`, `analysis_code/results/seed_variance.json` | Fine-tuning seeds 1 to 4 and seed variance |
| `analysis_code/results/blast_vs_plm`, `analysis_code/results/d3_blast` | BLAST baseline results and annotations |
| `paper_tables/` | `make_tables.py` regenerates the table bodies of the paper from the JSON files, and `make_triple_test_extras.py` regenerates the reference-class and power tables of the triple test and Figure 1 |

## Paper to script to result
| Paper component | Script | Result files |
|---|---|---|
| Embeddings and probes (MM, LR, MLP) | `02_extract_embeddings.py`, `18_probe_stats.py` | `results/analysis/stats`, `stats_hom` |
| Fine-tuning and seeds | `04_finetune_esm2.py`, `14_seed_variance.py` | `results/<model>/<task>`, `results_seed1` to `results_seed4` |
| D4 cleaning and re-split | `22_clean_d4_positives.py`, `24_resplit_d4.py` | `data/splits/signal_peptide`, `data/d4_cleaning` |
| Controls C1 to C5 | `16_build_controls.py` | `data/splits_ctrl`, `data/provenance/controls_report.json` |
| CAPTP keyword check and D3 sensitivity | `23_captp_keyword_check.py`, `25_d3_keyword_sensitivity.py` | `results/captp_check`, `results/captp_check_d3`, `results/analysis/d3_keyword_sensitivity_*.json` |
| D3h split | `20_resplit_d3_homology.py` | `data/splits_ctrl/peptide_tox_hom` |
| Direction geometry and permutation test | `17_direction_geometry.py` | `results/analysis/geometry`, `geometry_hom` |
| Signed transfer | `18_probe_stats.py` | `results/analysis/stats` |
| Shortcut baselines | `11_shortcut_baselines.py`, `19_baselines.py` | `results/analysis/baselines_esm2_<size>.json` |
| BLAST baseline | `08_blast_vs_plm.py` | `results/blast_vs_plm` |
| Rank-one ablation | `21_rank_one_ablation.py` | `results/analysis/causal_reduced` (one layer at two-thirds depth, 10 null draws) |
| D5 | `01_build_dataset5_proteinmpnn.py`, `eval_dataset5.py` | `results/analysis/dataset5`, `d5_construction` |
| Leakage audit | `12_cross_dataset_leakage.py` | `leakage_rederived`, `results/analysis/leakage`, `results/analysis/leakage_kmer`, `data/provenance/leakage_kmer_audit.json` |
| Full rerun of everything that depends on D4 and C1 | `run_rerun.sh` | see `analysis_code/RERUN_README.md` |

## D5 design sequences
The ProteinMPNN design sequences of D5 are biosecurity-sensitive and are not part of this repository. Only aggregate reports, BLAST summary tables and result files are released. `analysis_code/scripts/01_build_dataset5_proteinmpnn.py` regenerates the design set locally from the seed structures listed in `d5_construction/seeds.csv`, and `eval_dataset5.py` evaluates it through `--d5-csv`.

## Licence
Code is released under the MIT licence (see `LICENSE`). Frozen splits derive from UniProt and TCDB records and keep their original terms.

## Regenerate the tables
```
cd paper_tables
python3 make_tables.py
python3 make_triple_test_extras.py
```
The table bodies and the figure are written to `paper_tables/out`.

## Settings
All four sizes use the same settings: 50 cluster-bootstrap resamples for geometry, 300 for probe intervals, 3000 draws for the pairwise-cosine nulls, 2000 permutations for the signed-transfer null (Holm floor 72/2001 = 0.036), and 10 draws for the ablation nulls (smallest attainable empirical p of 0.09, so effect sizes are reported). Fine-tuning uses seeds 42 and 1 to 4 at every size.

## Reproduction
`paper_tables/make_tables.py` and `paper_tables/make_triple_test_extras.py` regenerate every generated table body and Figure 1 of the paper from the JSON files in `analysis_code/results/` and `analysis_code/results_seed1` to `results_seed4`. The analysis stages are chained in `analysis_code/scripts/run_pipeline.sh`. They need a GPU, MMseqs2, BLAST+ and network access for the model weights, and `analysis_code/data/splits` supplies the frozen inputs.
