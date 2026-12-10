#!/bin/bash
# Gate 0 learning-curve runs: identical settings, only the encoder differs. Evaluates 50 episodes (same seeds) at 25k/50k/100k.
# Resume an interrupted run with: --resume runs/aloha/<run folder>   (same other args)
cd "$(dirname "$0")/.."
export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi;print(certifi.where())")
for enc in yolo11n.pt resnet18; do
  .venv/bin/python benchmarks/aloha.py train --head act --encoder $enc --steps 100000 --batch 8 \
    --ckpt-every 25000 --eval-at 25000,50000,100000 --eval-episodes 50 --out runs/aloha \
    > "runs/aloha_${enc%%.*}_100k.log" 2>&1
done
