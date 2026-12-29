#!/bin/bash
# One entry point for the whole project. Run ./run.sh with no arguments for help.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
REF=.venv-ref/bin/python
TASK=${TASK:-transfer}
P3_POOL=${P3_POOL:-}
SEG_FUSE=${SEG_FUSE:-}
SEED_LEROBOT=${SEED:-1000}  # the seed LeRobot used
SEED=${SEED:-0}

usage() { cat <<'TXT'
Usage: ./run.sh <command>

  setup            install Python 3.11 and pinned packages into this folder (nothing system-wide)
  check            quick tests on the CPU
  demo             train YOLO26n for 5,000 steps, then test it on 10 episodes and save a video
  pilot            rerun the early pilot: YOLO11n and ResNet18, 5,000 steps, 10 episodes each
  full             YOLO26n, 100,000 steps, 50 test episodes at 25k, 50k and 100k (hours)
                   if interrupted, run it again: it continues from the last checkpoint
  eval <model>     test a trained model folder or Hugging Face repo on 50 episodes
  benchmark <model>  500 episodes with 3 parallel workers (WORKERS=4 to change), next to the published ACT
  video <model>    record test episodes to runs/video.gif and .mp4 (SEEDS=1000,1001,1002)
  summary          tabulate your own finished runs in runs/summary.md

LeRobot's own ACT with a YOLO26n or ResNet18 encoder (separate environment, about 18 GB of cached frames):
  lerobot-setup              install LeRobot into .venv-ref
  lerobot-train              80,000 steps, 480x640 images, 50 test episodes every 20,000 steps
                             continues from its last checkpoint if interrupted; ENCODERS=resnet18 for the control
  lerobot-benchmark <model>  500 episodes; also accepts lerobot/act_aloha_sim_transfer_cube_human

Options (put before the command):
  TASK=insertion   peg insertion instead of cube transfer
  SEED=1           another training seed
  ENCODERS="yolo26n.pt yolo26s.pt"   which encoders 'demo' and 'full' train
  P3_POOL=12x16    keep more detail from YOLO's finest feature map in 'full' (default 8x8)
  SEG_FUSE=1       in 'full', replace the finest map with the one YOLO's mask branch fuses; needs ENCODERS=yolo26n-seg.pt
Example: TASK=insertion ./run.sh demo
TXT
}

env_ready() {
  if [ "${1:-}" = lerobot ]; then PY=$REF; [ -f .venv-ref/.ready ] || { echo "Not installed yet. Run: ./run.sh lerobot-setup"; exit 1; }
  else [ -f .venv/.ready ] || { echo "Not installed yet. Run: ./run.sh setup"; exit 1; }; fi
  SSL_CERT_FILE=$($PY -c 'import certifi; print(certifi.where())'); export SSL_CERT_FILE
  # Linux without a display renders off-screen through EGL
  if [ "$(uname)" = Linux ] && [ -z "${DISPLAY:-}" ]; then export MUJOCO_GL=${MUJOCO_GL:-egl}; fi
}

find_uv() {
  if command -v uv >/dev/null; then uv=uv; else
    [ -x .venv-tools/bin/uv ] || { python3 -m venv .venv-tools && .venv-tools/bin/python -m pip -q install uv; }
    uv=.venv-tools/bin/uv
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.venv-tools/cache}" UV_PYTHON_INSTALL_DIR="$PWD/.venv-tools/python"
  fi
}

setup() {
  find_uv
  [ -x $PY ] || $uv venv --python 3.11 .venv
  $uv pip install --python $PY -r requirements/dev.txt
  touch .venv/.ready
  echo; echo "Ready. Next: ./run.sh check, then ./run.sh demo"
}

lerobot_setup() {
  find_uv
  [ -x $REF ] || $uv venv --python 3.11 .venv-ref
  $uv pip install --python $REF -r requirements/lerobot.txt --overrides requirements/lerobot-overrides.txt
  touch .venv-ref/.ready
  echo; echo "Ready. Next: ./run.sh lerobot-train"
}

prep() { $PY benchmarks/aloha.py prep --task "$TASK"; }   # returns at once if the data is already prepared

train() { $PY benchmarks/aloha.py train --task "$TASK" --head act --seed "$SEED" --batch 8 "$@"; }

full() {
  local steps=100000 enc name prev resume d
  for enc in ${ENCODERS:-yolo26n.pt}; do
    name="act-$(basename "${enc%%.*}")-pool${P3_POOL}${SEG_FUSE:+-fuse}-pretrained-${steps}st-s${SEED}-"
    [ "$TASK" = transfer ] || name="$TASK-$name"
    resume=""; prev=""
    for d in runs/aloha/"$name"*/; do
      [ -d "$d" ] || continue
      if [ -f "$d/results.json" ]; then prev=$d; elif [ -f "$d/resume.pt" ]; then resume=${d%/}; fi
    done
    if [ -n "$prev" ]; then echo "$enc already finished: $prev"; continue; fi
    train --encoder "$enc" --cvae-mask-pad --p3-pool "$P3_POOL" ${SEG_FUSE:+--seg-fuse} --steps $steps --ckpt-every 5000 \
      --eval-at 25000,50000,100000 --eval-episodes 50 ${resume:+--resume "$resume"}
  done
}

cmd=${1:-help}; [ $# -gt 0 ] && shift
case $cmd in
  setup)   setup ;;
  check)   env_ready; $PY -m pytest -q tests ;;
  demo)    env_ready; prep; for e in ${ENCODERS:-yolo26n.pt}; do train --encoder "$e" --cvae-mask-pad --steps 5000 --eval-episodes 10; done
           $PY scripts/summarize_results.py ;;
  pilot)   env_ready; TASK=transfer; prep; for e in yolo11n.pt resnet18; do train --encoder "$e" --steps 5000 --eval-episodes 10; done
           $PY scripts/summarize_results.py ;;
  full)    env_ready; prep; full; $PY scripts/summarize_results.py ;;
  eval)    [ $# -ge 1 ] || { echo "Usage: ./run.sh eval <model folder or Hugging Face repo>"; exit 1; }
           env_ready; m=$1; shift; $PY benchmarks/aloha.py eval --task "$TASK" --seed 1000 --episodes 50 --ckpt "$m" "$@" ;;
  benchmark) [ $# -ge 1 ] || { echo "Usage: ./run.sh benchmark <model folder or Hugging Face repo>"; exit 1; }
           env_ready; m=$1; shift; $PY benchmarks/benchmark.py --task "$TASK" --workers "${WORKERS:-3}" --ckpt "$m" "$@" ;;
  video)   [ $# -ge 1 ] || { echo "Usage: ./run.sh video <model folder or Hugging Face repo>"; exit 1; }
           env_ready; m=$1; shift; $PY scripts/record_video.py --task "$TASK" --seeds "${SEEDS:-1000,1001,1002}" --ckpt "$m" "$@" ;;
  lerobot-setup) lerobot_setup ;;
  lerobot-train) env_ready lerobot; $PY benchmarks/lerobot_act.py prep --task "$TASK"
           for e in ${ENCODERS:-yolo26n.pt}; do $PY benchmarks/lerobot_act.py train --task "$TASK" --encoder "$e" --seed "$SEED_LEROBOT" "$@"; done ;;
  lerobot-benchmark) [ $# -ge 1 ] || { echo "Usage: ./run.sh lerobot-benchmark <model folder or Hugging Face repo>"; exit 1; }
           env_ready lerobot; m=$1; shift; $PY benchmarks/benchmark.py --task "$TASK" --workers "${WORKERS:-3}" --ckpt "$m" "$@" ;;
  summary) env_ready; $PY scripts/summarize_results.py ;;
  help|-h|--help) usage ;;
  *) echo "Unknown command: $cmd"; echo; usage; exit 1 ;;
esac
