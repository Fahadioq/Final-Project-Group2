#!/usr/bin/env bash
# Train and evaluate every experiment, one run after another on the shared GPU.
#   bash Code/scripts/stage_data.sh C R N && PYTHON=~/dl-venv/bin/python bash Code/scripts/run_experiments.sh
# Run inside tmux. Run ids: <split>_<backbone>_s<seed>, plus _binary, _viewN or _viewR for the ablations.
# Finished runs are skipped and unfinished ones start over, so re-running continues after an interruption.
# Progress: ~/of_data/logs/runs/queue.log (one line per run); full output in ~/of_data/logs/runs/<run-id>.log.
set -uo pipefail
ulimit -n "$(ulimit -Hn)"                   # view N reads both the N and C shard files; the default limit of
                                            # 1024 open files is too low and the data loader stops with errno 24
cd "$(dirname "$0")/../.."                  # repo root, so Code/... paths work from anywhere
PY=${PYTHON:-python}
OF_DATA=${OF_DATA:-$HOME/of_data}
SPLITS=$OF_DATA/splits
RUNS=$OF_DATA/runs                          # train.py's default run folder
LOGS=$OF_DATA/logs/runs
mkdir -p "$LOGS"
FAMILIES="flux1 flux2 proprietary sd12 sd35 sdxl video"
BASE=baseline/all_families

log() { echo "$(LC_ALL=C date '+%a %H:%M') $*" | tee -a "$LOGS/queue.log"; }

# run <run-id> <split> [train.py flags]: train, then score every test set in the split
run() {
  local id=$1 split=$SPLITS/$2.parquet; shift 2
  if grep -q '"eval"' "$RUNS/$id/metrics.json" 2>/dev/null; then log "skip   $id"; return 0; fi
  log "start  $id"
  if bash Code/scripts/gpu_run.sh "$PY" Code/train.py --split "$split" --run-id "$id" --overwrite "$@" > "$LOGS/$id.log" 2>&1 &&
     bash Code/scripts/gpu_run.sh "$PY" Code/evaluate.py --run "$RUNS/$id" --split "$split" >> "$LOGS/$id.log" 2>&1; then
    log "done   $id"
  else
    log "FAILED $id (see $LOGS/$id.log)"; return 1
  fi
}

# robust <run-id> <split>: E4 JPEG sweep on every image, and E3 format flip (JPEG on fakes only); no training
robust() {
  local id=$1 split=$SPLITS/$2.parquet
  if grep -q '@jpeg60' "$RUNS/$id/metrics.json" 2>/dev/null; then log "skip   $id robustness"; return 0; fi
  log "start  $id robustness"
  if bash Code/scripts/gpu_run.sh "$PY" Code/evaluate.py --run "$RUNS/$id" --split "$split" \
       --jpeg 95 85 75 60 50 --jpeg-fakes 75 > "$LOGS/${id}_robustness.log" 2>&1; then
    log "done   $id robustness"
  else
    log "FAILED $id robustness (see $LOGS/${id}_robustness.log)"
  fi
}

# 0. Smoke tests: 50 steps of each new setting. If one fails, nothing else starts.
run smoke_convnext_tiny $BASE --max-steps 50 --overwrite --set backbone=convnext_tiny || exit 1
run smoke_binary        $BASE --max-steps 50 --overwrite --set two_heads=false || exit 1
run smoke_viewN         $BASE --max-steps 50 --overwrite --set view=N --set jpeg_equalize=false || exit 1
run smoke_viewR         $BASE --max-steps 50 --overwrite --set view=R || exit 1

# 1. E0 baseline: ResNet-50 x 3 seeds, ConvNeXt-T x 3 seeds
for s in 0 1 2; do run ${BASE/\//_}_resnet50_s$s $BASE --set seed=$s; done
for s in 0 1 2; do run ${BASE/\//_}_convnext_tiny_s$s $BASE --set backbone=convnext_tiny --set seed=$s; done

# 2. E1 train on one family: ResNet-50, one seed (plus the SDXL style ablation)
for f in $FAMILIES sdxl_with_anime; do run single_family_${f}_resnet50_s0 single_family/$f; done

# 3. E2 leave one family out: ResNet-50 x 3 seeds
for s in 0 1 2; do
  for f in $FAMILIES; do run leave_one_out_without_${f}_resnet50_s$s leave_one_out/without_$f --set seed=$s; done
done

# 4. E5 ablation: binary-only head for E0 (3 seeds) and E2 (one seed)
for s in 0 1 2; do run ${BASE/\//_}_resnet50_s${s}_binary $BASE --set seed=$s --set two_heads=false; done
for f in $FAMILIES; do run leave_one_out_without_${f}_resnet50_s0_binary leave_one_out/without_$f --set two_heads=false; done

# 5. E3 pixel protocols for E0 and E2: N = native crops without JPEG equalization, R = resized whole image
run ${BASE/\//_}_resnet50_s0_viewN $BASE --set view=N --set jpeg_equalize=false
for f in $FAMILIES; do
  run leave_one_out_without_${f}_resnet50_s0_viewN leave_one_out/without_$f --set view=N --set jpeg_equalize=false
done
run ${BASE/\//_}_resnet50_s0_viewR $BASE --set view=R
for f in $FAMILIES; do run leave_one_out_without_${f}_resnet50_s0_viewR leave_one_out/without_$f --set view=R; done

# 6. E2 with the secondary backbone: ConvNeXt-T, one seed
for f in $FAMILIES; do
  run leave_one_out_without_${f}_convnext_tiny_s0 leave_one_out/without_$f --set backbone=convnext_tiny
done

# 7. E4 robustness and E3 format flip on the E0 and E2 models (ResNet-50, seed 0)
robust ${BASE/\//_}_resnet50_s0 $BASE
for f in $FAMILIES; do robust leave_one_out_without_${f}_resnet50_s0 leave_one_out/without_$f; done

log "ALL DONE"
