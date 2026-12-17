#!/usr/bin/env bash
# The large job (README §5.17): ~1.2M tasks, one pass, warm-started from the pilot.
#
#   cd train_tf
#   ./run_large.sh data      # chunks 2..LAST, 7 single-threaded CPU processes   (~25 min)
#   ./run_large.sh train     # one pass over chunks 1..LAST on the GPU            (~15 h)
#   ./run_large.sh resume    # continue train after an interruption (from last.pt)
#   ./run_large.sh post      # test-set curves + the five fixed densities         (~30 min)
#   ./run_large.sh all       # data, then train, then post
#
# Settings (decided 2026-12-16): K = 10 bins/branches, width 11, 9 blocks, n = 2500,
# 64 queries per training task, batch 16, AdamW lr 3e-4 (500-step warm-up, cosine down to
# a floor of 3e-5 = 10% of peak over the single pass), warm start from
# runs/pilot_K10_v0/best.pt. Validation: 500-task subset every 500 steps; full validation +
# checkpoint every 5,000 steps; best.pt = lowest full-validation KL. caffeinate keeps the
# Mac awake while a stage runs.
set -euo pipefail
cd "$(dirname "$0")"
PY=../sim/.venv/bin/python
LAST=${LAST:-60}                       # chunks 1..LAST, 20,000 tasks each -> 1.2M tasks
# Run names: tf_n<context rows>_s<total training steps, warm start included> (README §5.22).
# The 2026-12-16 run was launched as large_K10_1p2M and renamed tf_n2500_s87500.
NAME=${NAME:?set NAME=tf_n<n>_s<total steps>, e.g. NAME=tf_n2500_s87500}
TRAIN_ARGS=(--name "$NAME" --chunk-range 1 "$LAST" --epochs 1 --lr 3e-4 --warmup 500 --lr-floor 0.1
            --K 10 --qkv-std 0.3 --v-std 0 --init runs/pilot_K10_v0/best.pt
            --eval-every 500 --eval-sub 500 --ckpt-every 5000)

data() {
  mkdir -p data logs
  # missing chunks only; each process single-threaded (7 at a time)
  for j in $(seq 2 "$LAST"); do
    [ -f "data/train_chunk$(printf %02d "$j").pt" ] || echo "$j"
  done | OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 caffeinate -i \
      xargs -P 7 -I{} sh -c "$PY make_data.py train {} > logs/make_chunk{}.txt 2>&1"
  n=$(ls data/train_chunk*.pt | wc -l | tr -d ' ')
  echo "chunks on disk: $n (expected $LAST)"
  [ "$n" -ge "$LAST" ]
}

train() {
  mkdir -p logs
  caffeinate -i $PY train.py "${TRAIN_ARGS[@]}" 2>&1 | grep --line-buffered -v Warning \
      | tee -a "logs/train_$NAME.txt"
}

resume() {
  caffeinate -i $PY train.py "${TRAIN_ARGS[@]}" --resume 2>&1 | grep --line-buffered -v Warning \
      | tee -a "logs/train_$NAME.txt"
}

post() {
  caffeinate -i $PY eval_test.py "$NAME"
  caffeinate -i $PY fixed_tasks.py tf "$NAME"
  $PY fixed_tasks.py report "$NAME"
  $PY plot_training.py "$NAME"
}

case "${1:-}" in
  data) data ;;
  train) train ;;
  resume) resume ;;
  post) post ;;
  all) data && train && post ;;
  *) echo "usage: $0 data | train | resume | post | all"; exit 1 ;;
esac
