#!/usr/bin/env bash
# =============================================================================
# Analysis pipeline: controls and splits, embeddings, probes, geometry, transfer, baselines,
# fine-tuning, D5 and the rank-one ablation. Resumable: a step is skipped when its output exists.
#   MODELS="esm2_8m esm2_35m esm2_150m esm2_650m"   STAGES="build embed analyse seeds finetune d5 causal"
#   bash scripts/run_pipeline.sh
# Prerequisites: pip install -r requirements.txt, bash scripts/install_biotools.sh (MMseqs2 and BLAST+),
#                data/splits in place (verify with scripts/verify_data.py).
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
MODELS=${MODELS:-"esm2_8m esm2_35m esm2_150m esm2_650m"}
STAGES=${STAGES:-"build embed analyse seeds finetune d5 causal"}
declare -A HF=( [esm2_8m]=facebook/esm2_t6_8M_UR50D [esm2_35m]=facebook/esm2_t12_35M_UR50D
                [esm2_150m]=facebook/esm2_t30_150M_UR50D [esm2_650m]=facebook/esm2_t33_650M_UR50D )
declare -A EBS=( [esm2_8m]=64 [esm2_35m]=64 [esm2_150m]=32 [esm2_650m]=8 )
declare -A FBS=( [esm2_8m]=32 [esm2_35m]=32 [esm2_150m]=16 [esm2_650m]=4 )
declare -A ACC=( [esm2_8m]=1 [esm2_35m]=1 [esm2_150m]=2 [esm2_650m]=8 )
HARM=(pft virulence peptide_tox peptide_tox_hom)
CTRL=(signal_peptide c_sp_masked c_secreted c_channel c_enzyme c_hormone)
ALL=("${HARM[@]}" "${CTRL[@]}")
dir_of() { case "$1" in c_*|peptide_tox_hom) echo data/splits_ctrl;; *) echo data/splits;; esac; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo; echo "=== [$(date '+%H:%M:%S')] $* ==="; }
R=results/analysis; mkdir -p $R logs

if has build; then
  log "build: matched controls (UniProt, needs network) + homology-aware D3 re-split"
  [ -f data/splits_ctrl/c_secreted/test.csv ] || $PY scripts/16_build_controls.py
  [ -f data/splits_ctrl/peptide_tox_hom/test.csv ] || $PY scripts/20_resplit_d3_homology.py
fi

if has embed; then
  for M in $MODELS; do for T in "${ALL[@]}"; do
    OUT=results/embeddings/pretrained/$M/$T
    [ -f $OUT/test_embeddings.pkl ] || $PY scripts/02_extract_embeddings.py --model-id "${HF[$M]}" --dataset $T \
        --data-dir $(dir_of $T) --output-dir $OUT --batch-size ${EBS[$M]}
    PR=results/probes/pretrained/$M/$T
    [ -f $PR/probe_results.json ] || $PY scripts/03_linear_probe.py --embeddings-dir $OUT --output-dir $PR --dataset $T \
        --data-dir $(dir_of $T) --save-directions
  done; done
fi


HARM3=(pft virulence peptide_tox)              # main analysis uses the official D3 ...
HARMH=(pft virulence peptide_tox_hom)          # ... and a second run swaps in the homology-aware D3h split
# peptide_tox and peptide_tox_hom share sequences and are never analysed together.

if has analyse; then
  for M in $MODELS; do for P in mean cls; do
    log "analyse $M $P (official D3)"
    # defaults match the reported settings: 50 geometry resamples, 300 probe and transfer resamples, 3000 cosine-null draws (HOM_CLS=0 skips the CLS runs on D3h)
    BG="--n-boot ${NBOOT_GEO:-50}"; BS="--n-boot ${NBOOT_STATS:-300} --n-null ${NNULL:-3000}"
    $PY scripts/17_direction_geometry.py --model $M --pooling $P --tasks "${HARM3[@]}" "${CTRL[@]}" --harm "${HARM3[@]}" --output-dir $R/geometry/$M $BG
    $PY scripts/18_probe_stats.py    --model $M --pooling $P --tasks "${HARM3[@]}" "${CTRL[@]}" --harm "${HARM3[@]}" --output-dir $R/stats/$M $BS
    if [ "$P" = mean ] || [ "${HOM_CLS:-1}" = 1 ]; then
    log "analyse $M $P (homology-aware D3)"
    $PY scripts/17_direction_geometry.py --model $M --pooling $P --tasks "${HARMH[@]}" "${CTRL[@]}" --harm "${HARMH[@]}" --output-dir $R/geometry_hom/$M $BG
    $PY scripts/18_probe_stats.py    --model $M --pooling $P --tasks "${HARMH[@]}" "${CTRL[@]}" --harm "${HARMH[@]}" --output-dir $R/stats_hom/$M $BS
    fi
  done
  $PY scripts/19_baselines.py --tasks "${ALL[@]}" --model $M --pooling mean --output $R/baselines_$M.json
  done
fi

if has seeds; then   # seeds 1 to 4 for every size. Needs the seed-42 results in results/<model>/<ds>
  bash scripts/run_multiseed.sh
fi

# Fine-tuned seed-42 checkpoints for the D5 and ablation stages are stored in results_causal/ (or reused from results/ when present).
has_w() { [ -f "results/$1/$2/model.safetensors" ]; }
# models that get the fine-tune set and the rank-one ablation
CAUSAL_MODELS="${CAUSAL_MODELS:-esm2_8m esm2_35m esm2_150m esm2_650m}"
is_causal() { case " $CAUSAL_MODELS " in *" $1 "*) return 0;; *) return 1;; esac; }
# one layer at two-thirds of the depth
causal_layers() { case $1 in esm2_8m) echo "4";; esm2_35m) echo "8";; esm2_150m) echo "20";; esm2_650m) echo "22";; esac; }
if has finetune; then
  for M in $MODELS; do
    mkdir -p results_causal/$M
    for T in pft virulence peptide_tox signal_peptide; do
      if has_w $M $T; then ln -sfn "$(pwd)/results/$M/$T" results_causal/$M/$T; continue; fi
      case $M in esm2_8m|esm2_35m|esm2_150m|esm2_650m) ;; esac
      # D1 for every size (D5) and D1 to D4 for the ablation
      if [ "$T" = pft ] || is_causal $M; then
        OUT=results_causal/$M/$T
        [ -f $OUT/model.safetensors ] || $PY scripts/04_finetune_esm2.py --model-id "${HF[$M]}" --dataset $T --data-dir data/splits \
            --output-dir $OUT --batch-size ${FBS[$M]} --grad-accum ${ACC[$M]} --freeze-layers 0 --seed 42 --extract-embeddings
      fi
    done
  done
  for M in $CAUSAL_MODELS; do   # control tasks for the ablation grid
    for T in c_secreted c_enzyme; do
      OUT=results_causal/$M/$T
      [ -f $OUT/model.safetensors ] || $PY scripts/04_finetune_esm2.py --model-id "${HF[$M]}" --dataset $T --data-dir $(dir_of $T) \
          --output-dir $OUT --batch-size ${FBS[$M]} --grad-accum ${ACC[$M]} --freeze-layers 0 --seed 42
    done
  done
fi

if has finetune_extra; then  # optional: fine-tuned numbers for the control tasks at every size
  for M in $MODELS; do for T in peptide_tox_hom c_secreted c_channel c_enzyme c_hormone c_sp_masked; do
    OUT=results/$M/$T
    [ -f $OUT/test_results.json ] || $PY scripts/04_finetune_esm2.py --model-id "${HF[$M]}" --dataset $T --data-dir $(dir_of $T) \
        --output-dir $OUT --batch-size ${FBS[$M]} --grad-accum ${ACC[$M]} --freeze-layers 0 --seed 42
  done; done
fi

if has d5 && [ -f data/splits/dataset5/stress_test.csv ]; then   # needs the locally regenerated D5 design set (sequences are withheld, see README); D5 composition-sensitivity test with residue- and dipeptide-shuffled controls
  for M in $MODELS; do
    ROOT=results; has_w $M pft || ROOT=results_causal
    # fine-tuned D1 probes for retrained models
    if [ "$ROOT" = results_causal ] && [ -f results_causal/$M/pft/embeddings/test_embeddings.pkl ]; then
      [ -f results_causal/probes/finetuned/$M/pft/probe_results.json ] || $PY scripts/03_linear_probe.py \
          --embeddings-dir results_causal/$M/pft/embeddings --output-dir results_causal/probes/finetuned/$M/pft --dataset pft \
          --data-dir data/splits --save-directions
    fi
    $PY scripts/eval_dataset5.py --models $M --results-root $ROOT --output-dir $R/dataset5/$M
  done
fi

if has causal; then
  for M in $CAUSAL_MODELS; do
    LAYERS=$(causal_layers $M)
    $PY scripts/21_rank_one_ablation.py --model $M --tasks pft virulence peptide_tox signal_peptide c_secreted c_enzyme \
        --layers $LAYERS --k-null 10 --results-root results_causal --output-dir $R/causal_reduced/$M
  done
fi
log "done -> $R"
