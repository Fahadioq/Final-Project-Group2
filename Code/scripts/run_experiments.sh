#!/usr/bin/env bash
# Train and evaluate every split, one run after another (about 3.5 hours on the A10G).
#   bash Code/scripts/run_experiments.sh        # inside tmux, after mount_nvme.sh and stage_data.sh C
# Order: smoke test, baseline, single-family, leave-one-out, then JPEG robustness on the baseline.
# Finished runs are skipped, so re-running continues after an interruption.
# Progress: ~/of_data/logs/runs/queue.log. PYTHON picks the interpreter (default: python).
set -uo pipefail
cd "$(dirname "$0")/../.."                  # repo root, so Code/... paths work from anywhere
PY=${PYTHON:-python}
OF_DATA=${OF_DATA:-$HOME/of_data}
SPLITS=$OF_DATA/splits
RUNS=$OF_DATA/runs                          # train.py's default run folder
LOGS=$OF_DATA/logs/runs
mkdir -p "$LOGS"

log() { echo "$(date '+%H:%M') $*" | tee -a "$LOGS/queue.log"; }

finished() {  # true when the run already has test results
  grep -q '"eval"' "$RUNS/$1/metrics.json" 2>/dev/null
}

run() {  # run <run-id> <split file> [extra train.py flags]
  local id=$1 split=$2; shift 2
  if finished "$id" && [ "$id" != smoke_all_families ]; then log "skip   $id (already done)"; return 0; fi
  log "start  $id"
  if bash Code/scripts/gpu_run.sh "$PY" Code/train.py --split "$split" --run-id "$id" "$@" > "$LOGS/$id.log" 2>&1 &&
     bash Code/scripts/gpu_run.sh "$PY" Code/evaluate.py --run "$RUNS/$id" --split "$split" >> "$LOGS/$id.log" 2>&1; then
    log "done   $id"
  else
    log "FAILED $id (see $LOGS/$id.log)"; return 1
  fi
}

BASELINE=$SPLITS/baseline/all_families.parquet
run smoke_all_families "$BASELINE" --max-steps 50 --overwrite || exit 1
run baseline_all_families "$BASELINE"
for f in "$SPLITS"/single_family/*.parquet; do run "single_family_$(basename "$f" .parquet)" "$f"; done
for f in "$SPLITS"/leave_one_out/*.parquet; do run "leave_one_out_$(basename "$f" .parquet)" "$f"; done

# JPEG robustness (every image compressed) and format flip (only fakes compressed) on the baseline
if grep -q '@fakejpeg75' "$RUNS/baseline_all_families/metrics.json" 2>/dev/null; then
  log "skip   baseline robustness (already done)"
else
  log "start  baseline robustness"
  if bash Code/scripts/gpu_run.sh "$PY" Code/evaluate.py --run "$RUNS/baseline_all_families" --split "$BASELINE" \
       --jpeg 95 85 75 65 50 --jpeg-fakes 75 > "$LOGS/baseline_robustness.log" 2>&1; then
    log "done   baseline robustness"
  else
    log "FAILED baseline robustness (see $LOGS/baseline_robustness.log)"
  fi
fi
log "ALL DONE"
