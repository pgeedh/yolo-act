# Reproducing the experiments

Everything here was run on one Apple M2 (8 GB) with PyTorch's MPS backend. Times are measured on that machine.

## 1. Requirements
- Python 3.11, `ffmpeg` (the dataset's videos are AV1; `prep` decodes them with ffmpeg).
- macOS arm64 or Linux. On headless Linux set `MUJOCO_GL=egl`; on macOS the runner defaults to `glfw`.
- About 3 GB of disk for the decoded frame cache and 250 MB per 100k-step run for checkpoints.

## 2. Setup
```
scripts/setup.sh          # creates .venv from requirements.txt (pinned versions)
```
On python.org macOS builds a download may fail with an SSL certificate error:
`export SSL_CERT_FILE=$(.venv/bin/python -c 'import certifi;print(certifi.where())')`.

## 3. Check the code (about 10 s, CPU, no downloads)
```
.venv/bin/pip install pytest && .venv/bin/python -m pytest -q tests
```

## 4. Data
```
.venv/bin/python benchmarks/aloha.py prep
```
Downloads `lerobot/aloha_sim_transfer_cube_human` (70 MB, MIT; 50 demos, 400 steps each), decodes the `top` camera to 192x256
and caches it in `benchmarks/data/` (2.9 GB, not committed). It asserts that the decoded frame count equals the table rows.

## 5. Pilot (about 10 and 16 minutes per encoder)
```
.venv/bin/python benchmarks/aloha.py train --head act --encoder yolo11n.pt --steps 5000 --eval-episodes 10
.venv/bin/python benchmarks/aloha.py train --head act --encoder resnet18   --steps 5000 --eval-episodes 10
```

## 6. Learning-curve pair (about 10 hours total)
```
scripts/reproduce_gate0.sh
```
Trains YOLO11n then ResNet18 for 100,000 steps (batch 8), saves a checkpoint every 25,000 steps, and evaluates 50 episodes at
25k, 50k and 100k with identical episode seeds (1000 to 1049). Interrupted? Re-run the same command with `--resume runs/aloha/<run folder>`.
Measured speed on the M2: about 0.125 s per step for YOLO11n and about 0.19 s per step for ResNet18.

## 7. Evaluate a checkpoint
```
.venv/bin/python benchmarks/aloha.py eval --ckpt runs/aloha/<run>/ckpt_50000 --episodes 50
```

## 8. Summaries and Hugging Face export
```
.venv/bin/python scripts/summarize_results.py                       # results/summary.md and .csv
.venv/bin/python benchmarks/export_hf.py --run runs/aloha/<run>     # builds hf_export/<run>/, uploads only with --push
```

## 9. The published reference (not reproduced yet)
The target is LeRobot's ACT on this dataset (87.6% over 500 episodes at 100,000 steps, per its model card). Use a separate
environment (`requirements-reference.txt`). This step is part of Gate 0 in `docs/STUDY.md` and has not been run, so no
comparison with the published number exists yet.

## Known differences from the original ACT
- Image resolution is 192x256 (original: 480x640) and the batch is 8.
- Extra text and state tokens in the context, and a different decoder (adaLN-modulated blocks), so this is ACT-style, not a port.
- The CVAE encoder does not mask padded steps of a chunk by default (`cvae_mask_pad=False`, which is what the reported runs used).
  Set `cvae_mask_pad=True` for ACT's behaviour.
- Success is the environment's own `is_success`; LeRobot's model card notes that scoring differences moved its own numbers
  between 68.0% and 87.6%.
- One seed per configuration so far. No claim of statistical significance is made.
