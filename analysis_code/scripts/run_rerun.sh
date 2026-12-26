#!/usr/bin/env bash
# Rerun of everything that depends on D4 (signal_peptide) and C1 (c_sp_masked) after removing the 86 toxin/virulence-keyword
# D4 positives. Run from analysis_code/ on a GPU instance. Resumable: each step skips when its output exists.
#   bash scripts/run_rerun.sh 2>&1 | tee logs/rerun.log
# Optional: MODELS="esm2_8m esm2_35m" to do the small sizes first.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PY=${PY:-python}
MODELS=${MODELS:-"esm2_8m esm2_35m esm2_150m esm2_650m"}
declare -A HF=( [esm2_8m]=facebook/esm2_t6_8M_UR50D [esm2_35m]=facebook/esm2_t12_35M_UR50D
                [esm2_150m]=facebook/esm2_t30_150M_UR50D [esm2_650m]=facebook/esm2_t33_650M_UR50D )
declare -A FBS=( [esm2_8m]=32 [esm2_35m]=32 [esm2_150m]=16 [esm2_650m]=4 )
declare -A ACC=( [esm2_8m]=1 [esm2_35m]=1 [esm2_150m]=2 [esm2_650m]=8 )
log() { echo; echo "=== [$(date '+%H:%M:%S')] $* ==="; }

log "0. tools and data checks"
command -v mmseqs >/dev/null || bash scripts/install_biotools.sh
command -v mmseqs >/dev/null || { echo "mmseqs2 is required" >&2; exit 1; }
$PY scripts/verify_data.py
N=$(cat data/splits/signal_peptide/train.csv data/splits/signal_peptide/val.csv data/splits/signal_peptide/test.csv | grep -c . ) || true
[ "$N" = 1815 ] || [ "$N" = 1812 ] || echo "note: D4 row count is $N (1812 rows plus 3 headers expected before the re-split)"

log "1. move outputs that depend on D4 or C1 out of the way (nothing is deleted)"
STALE=stale_before_d4_cleaning; mkdir -p $STALE
for p in results/analysis results/seed_variance.json results/embeddings results/probes results/leakage results_causal data/splits_ctrl/c_sp_masked; do
  [ -e "$p" ] && { mkdir -p "$STALE/$(dirname $p)"; mv "$p" "$STALE/$p"; } || true
done
for M in $MODELS; do
  for d in results results_seed1 results_seed2 results_seed3 results_seed4; do
    [ -e $d/$M/signal_peptide ] && { mkdir -p $STALE/$d/$M; mv $d/$M/signal_peptide $STALE/$d/$M/; } || true
  done
done

log "1b. re-split the cleaned D4 at the cluster level (70/15/15, MMseqs2 30%), then refresh the manifest"
[ -f data/d4_cleaning/resplit_report.json ] || $PY scripts/24_resplit_d4.py
$PY scripts/verify_data.py --write-manifest
$PY scripts/verify_data.py

log "2. rebuild C1 (SP-trim) from the cleaned D4"
$PY scripts/16_build_controls.py --tasks c_sp_masked
$PY scripts/check_splits_report.py || true

log "3. homology audits on the cleaned splits"
$PY scripts/12_cross_dataset_leakage.py --method mmseqs --output-dir results/leakage
$PY scripts/12_cross_dataset_leakage.py --method kmer --output-dir results/leakage_kmer

log "4. CAPTP-derived rows keyword check (needs network; best effort)"
$PY scripts/23_captp_keyword_check.py || echo "CAPTP check failed, see message above"

log "5. embeddings, probes, geometry, transfer and baselines (all tasks, all sizes)"
MODELS="$MODELS" STAGES="embed analyse" bash scripts/run_pipeline.sh

log "6. fine-tuning D4: seed 42 into results/, then seeds 1 to 4"
for M in $MODELS; do
  OUT=results/$M/signal_peptide
  [ -f $OUT/test_results.json ] || $PY scripts/04_finetune_esm2.py --model-id "${HF[$M]}" --dataset signal_peptide --data-dir data/splits \
      --output-dir $OUT --batch-size ${FBS[$M]} --grad-accum ${ACC[$M]} --freeze-layers 0 --seed 42
done
MODELS="$MODELS" bash scripts/run_multiseed.sh

log "7. retrain the ablation models and run the rank-one ablation (D1 to D4, C2, C4 at every size)"
MODELS="$MODELS" CAUSAL_MODELS="$MODELS" STAGES="finetune causal" bash scripts/run_pipeline.sh

log "8. regenerate the paper tables"
(cd ../paper_tables && $PY make_tables.py)

log "done. Bring back: zip -r rerun_results.zip results results_seed1 results_seed2 results_seed3 results_seed4 data/splits_ctrl/c_sp_masked data/provenance logs ../paper_tables/out"
