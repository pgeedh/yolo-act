# Reproducing the experiments

The commands are in the [README](../README.md); this page covers what they do. The YOLO26n runs used an Apple M6 (16 GB), and
the early pilot an Apple M2 (8 GB), both with PyTorch's MPS backend. Linux is supported by the scripts but has not been tested.

## 1. Setup
`./run.sh setup` installs Python 3.11 and the pinned packages from `requirements.txt` into `.venv`, using `uv`. If `uv` is not installed, it
is placed in `.venv-tools`. Nothing is installed system-wide, and `ffmpeg` is bundled.

## 2. Data
`demo`, `pilot` and `full` prepare the data the first time. The cube-transfer set is `lerobot/aloha_sim_transfer_cube_human` (MIT; 50 demos of
400 steps). The `top` camera is decoded to 192x256 and cached in `benchmarks/data/` (2.9 GB, not committed). Preparation stops with an error
if the number of decoded frames does not match the table. `TASK=insertion` uses `lerobot/aloha_sim_insertion_human` (50 demos of 500 steps).

## 3. Settings
| | `pilot` | `demo` | `full` |
|---|---|---|---|
| Encoders | YOLO11n, ResNet18 | YOLO26n | YOLO26n |
| Steps | 5,000 | 5,000 | 100,000 |
| Test episodes | 10 | 10 | 50 at 25k, 50k, 100k |
| CVAE masks padded steps | no (as reported) | yes (as in ACT) | yes (as in ACT) |

All use the ACT head, batch 8, learning rate 1e-4 (1e-5 for the encoder), seed 0. Test episodes always start from seeds 1000 upward, so every
model faces the same starting positions. `full` saves a checkpoint every 5,000 steps.

## 4. What will and won't match exactly
Seeds and package versions are fixed, but GPU results are not bit-identical across machines. A resumed run also draws its training batches in a
different order from an uninterrupted one. Expect similar success rates, not identical ones.

## 5. Time
On the M2, YOLO11n took about 0.125 s per step and ResNet18 about 0.19 s. On an Apple M6 (16 GB), YOLO26n takes about 0.08 s per step
and a test episode up to 9 s, so `full` took 2 h 28 min. `lerobot-train` takes about 0.3 s per step and took 6 h 51 min.
Both times include the tests during training.

## 6. Publish a trained model
`.venv/bin/python benchmarks/export_hf.py --run runs/aloha/<run>` builds a Hugging Face folder in `hf_export/`. It uploads only
with `--push`.

## 7. The published reference (tested here on 50 episodes)
The reference is LeRobot's trained ACT, [`lerobot/act_aloha_sim_transfer_cube_human`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human)
(80,000 steps). Its `eval_info.json` reports 415 of 500 successes (83.0%) on episode seeds 1000 to 1499, and 38 of 50 (76%) on seeds 1000 to
1049, the 50 that `./run.sh full` uses. A model trained with the original ACT code scored 68.0% in the same test. LeRobot's
weights scored 39 of 50 in our simulator on seeds 1000 to 1049. We have not run them on all 500 seeds. To do so:
`./run.sh lerobot-setup`, then `./run.sh lerobot-benchmark lerobot/act_aloha_sim_transfer_cube_human`.

## Known differences from the original ACT
These apply to our own policy (`vlam.py`), not to `lerobot-train`, which runs LeRobot's ACT code.
- Image resolution is 192x256 (original: 480x640) and the batch is 8.
- Extra text and state tokens in the context, and a different decoder (adaLN-modulated blocks), so this is ACT-style, not a port.
- The CVAE encoder does not mask padded steps of a chunk by default, and the pilot ran that way. `demo` and `full`
  switch masking on, as in ACT.
- Success is the environment's own `is_success`; LeRobot's model card notes that scoring differences moved its own numbers
  between 68.0% and 83.0%.
- One seed per configuration so far. Differences between training seeds have not been measured.
