#!/bin/bash
# Gate 0 learning-curve pair: YOLO11n vs ResNet18, 100,000 steps each, evaluated at 25k/50k/100k on 50 episodes.
# About 10 hours on an Apple M2 (see docs/REPRODUCE.md). Resume an interrupted run with --resume <run folder>.
set -e
cd "$(dirname "$0")/.."
.venv/bin/python benchmarks/aloha.py prep
./benchmarks/run_aloha_100k.sh
.venv/bin/python scripts/summarize_results.py
