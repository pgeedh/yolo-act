# Experiment log

Newest first. Success is the simulator's own `is_success` flag. Intervals are 95% Wilson. Test episodes use seeds 1000 upward, so every model
gets the same starting positions. Settings, logs and
per-episode scores are in [`results/runs`](../results/runs).

![Success during training](figures/learning_curves.svg)

## 7. Fused map from the segmentation branch, 100,000 steps

**Status: finished, no clear effect** (29 December 2026).
Records: [`results/runs/yolo26n-seg-fuse-100k`](../results/runs/yolo26n-seg-fuse-100k).

**Question:** YOLO26's mask branch adds P4 and P5 to P3 and passes the sum through one convolution (`Proto26.feat_fuse`) before it makes mask
prototypes. Does that map help the robot pick up the cube more than plain P3? Suggested by Glenn Jocher of Ultralytics in
[this discussion](https://github.com/ultralytics/ultralytics/discussions/27941).

**Only change from run 6:** the fused map replaces P3. It has the same shape (64 channels, 24x32) and is pooled to 8x8 as before, so the policy
still gets 84 visual tokens. P4, P5, weights, seed, data and training settings are the same. The three extra convolutions add 62 thousand
parameters. Command: `ENCODERS=yolo26n-seg.pt SEG_FUSE=1 ./run.sh full`.

**Measures, fixed in advance:** on seeds 1000 to 1499 with the final model, first the lift rate (reward of 2 or more), then the success rate,
each compared seed by seed with run 6. Run 3 (415/500 and 372/500) is a second reference, but it differs in the starting weights too.

| Same 500 seeds | Run 6 (plain P3) | This run (fused map) | Only run 6 | Only this run | Exact paired p |
|---|---|---|---|---|---|
| Lifted the cube | 356/500 (71.2%) | 355/500 (71.0%) | 67 | 66 | 1.0 |
| **Success** | 292/500 (58.4%) | **303/500 (60.6%, interval 56% to 65%)** | 61 | 72 | 0.39 |

**Result:** the fused map did not change lifting. Success was 2.2 points higher, which is within test noise. Run 3, from the detection weights, is
still well ahead (415 lifts and 372 successes, both p < 0.001).

**Failures:** of 197, the robot never lifted the cube in 145 and lifted it without completing the handover in 52. Run 6 had 144 and 64.

| Step | Success, run 6 | Success, this run | Lifted, run 6 | Lifted, this run |
|---|---|---|---|---|
| 25,000 | 25/50 | 30/50 | 35/50 | 33/50 |
| 50,000 | 25/50 | 30/50 | 34/50 | 32/50 |
| 100,000 | 28/50 | 31/50 | 31/50 | 33/50 |

**Interruption:** training stopped at step 46,400 and continued from the checkpoint at 45,000, so the order of training batches after that point
differs from run 6. The Mac was also running other jobs, so the recorded training time is not comparable with the other runs.

**Limits:** one training seed each. The fused map was tried only in place of P3, at 8x8, and not with the detection weights, which have no mask branch.

## 6. Segmentation weights instead of detection weights, 100,000 steps

**Status: finished, clearly worse** (28 to 29 December 2026; 2 h 42 min for training and the three 50-episode tests).
Records: [`results/runs/yolo26n-seg-100k`](../results/runs/yolo26n-seg-100k).

**Question:** does starting from YOLO26n weights trained for segmentation, rather than detection, help the robot pick up the cube? Suggested by
Glenn Jocher of Ultralytics in [this discussion](https://github.com/ultralytics/ultralytics/discussions/27941).

**Only change from run 3:** the YOLO backbone and neck start from `yolo26n-seg.pt` instead of `yolo26n.pt`. The segmentation head is removed, so
the policy has the same layers and size (13.48M parameters). P3 is pooled to 8x8 as in run 3. Seed, data and training settings are the same.
Command: `ENCODERS=yolo26n-seg.pt ./run.sh full`.

**Measures, fixed in advance:** on seeds 1000 to 1499 with the final model, first the lift rate (reward of 2 or more; run 3: 415/500), then the
success rate (run 3: 372/500), each compared seed by seed.

| Same 500 seeds | Run 3 (detection) | This run (segmentation) | Only run 3 | Only this run | Exact paired p |
|---|---|---|---|---|---|
| Lifted the cube | 415/500 (83.0%) | 356/500 (71.2%) | 93 | 34 | < 0.001 |
| **Success** | 372/500 (74.4%) | **292/500 (58.4%, interval 54% to 63%)** | 116 | 36 | < 0.001 |

**Result:** the policy that started from segmentation weights lifted the cube less often and completed fewer handovers. Both gaps are far larger
than test noise.

**Failures:** of 208, the robot never lifted the cube in 144 and lifted it without completing the handover in 64. Run 3 had 85 and 43.

| Step | Success, run 3 | Success, this run | Lifted, run 3 | Lifted, this run |
|---|---|---|---|---|
| 25,000 | 31/50 | 25/50 | 34/50 | 35/50 |
| 50,000 | 30/50 | 25/50 | 37/50 | 34/50 |
| 100,000 | 35/50 | 28/50 | 38/50 | 31/50 |

**Limits:** one training seed each. The p-values cover the test episodes only, so part of the gap could come from variation between training runs.

## 5. Finer P3 features, 100,000 steps

**Status: finished, did not help** (24 December 2026; 3 h 10 min for training and the three 50-episode tests).
Records: [`results/runs/yolo26n-finer-p3-100k`](../results/runs/yolo26n-finer-p3-100k).

**Question:** does keeping more detail from YOLO's finest feature map help the robot pick up the cube? Suggested by Glenn Jocher of Ultralytics in
[this discussion](https://github.com/ultralytics/ultralytics/discussions/27941), after run 3 failed to lift the cube in 85 of 500 episodes.

**Only change from run 3:** the P3 map (24x32) is averaged to 12x16 instead of 8x8, so one token covers 16x16 pixels instead of 24x32. This gives 212
visual tokens instead of 84. P4, P5, seed, data and training settings are the same. Command: `P3_POOL=12x16 ./run.sh full`.

**Measures, fixed in advance:** on seeds 1000 to 1499 with the final model, first the lift rate (reward of 2 or more; run 3: 415/500), then the
success rate (run 3: 372/500), each compared seed by seed.

| Same 500 seeds | Run 3 (P3 8x8) | This run (P3 12x16) | Only run 3 | Only this run | Exact paired p |
|---|---|---|---|---|---|
| Lifted the cube | 415/500 (83.0%) | 402/500 (80.4%) | 59 | 46 | 0.24 |
| **Success** | 372/500 (74.4%) | **350/500 (70.0%, interval 66% to 74%)** | 67 | 45 | 0.047 |

**Result:** the finer grid did not improve lifting, which was the aim. Success was 4.4 points lower. That is borderline for these two trained models,
and the p-values do not cover variation between training runs, so it does not show that a finer P3 is harmful.

**Failures:** of 150, the robot never lifted the cube in 98 and lifted it without completing the handover in 52. Run 3 had 85 and 43.

| Step | Success, run 3 | Success, this run | Lifted, run 3 | Lifted, this run |
|---|---|---|---|---|
| 25,000 | 31/50 | 30/50 | 34/50 | 36/50 |
| 50,000 | 30/50 | 36/50 | 37/50 | 39/50 |
| 100,000 | 35/50 | 33/50 | 38/50 | 36/50 |

The lead at 50,000 steps did not last. The 50-episode tests are too small to rank the two models.

**Not tested:** other P3 grids, such as the full 24x32; larger input images with this grid; other pretrained weights (run 6 tries segmentation).

**Limits:** one training seed each, so a small difference could come from the training run rather than the change.

## 4. LeRobot's ACT with YOLO26n instead of ResNet18, 80,000 steps

**Status: finished** (23 to 24 December 2026; 6 h 51 min for training and the four 50-episode tests).

**Question:** with everything else as in LeRobot's published ACT, how does a YOLO26n encoder compare with their ResNet18?

| | |
|---|---|
| Command | `./run.sh lerobot-train` |
| Records | [`results/runs/lerobot-act-yolo26n-80k`](../results/runs/lerobot-act-yolo26n-80k) |
| Same as published | LeRobot's ACT code (0.4.4), 480x640 images, 50 demos, batch 8, AdamW at 1e-5, dropout 0.1, seed 1000, 80,000 steps, 100 actions executed per look |
| Different | YOLO26n backbone and neck (its stride-32 map) in place of ResNet18; images scaled 0 to 1 instead of ImageNet normalisation; Apple M6 and PyTorch 2.15 instead of an A100 |
| Size | 42.6M parameters, of which YOLO26n is 2.3M |

**Main measure, fixed in advance:** success of the 80,000-step model on seeds 1000 to 1499, against 415/500 for the published model. The 50-episode
tests at 20k, 40k and 60k are for watching progress only.

| Step | Success | 95% interval | Mean max reward (of 4) |
|---|---|---|---|
| 20,000 | 26/50 (52%) | 39% to 65% | 2.88 |
| 40,000 | 33/50 (66%) | 52% to 78% | 3.16 |
| 60,000 | 35/50 (70%) | 56% to 81% | 3.28 |
| 80,000 | 36/50 (72%) | 58% to 83% | 3.30 |

**Main result: 337/500 (67.4%, interval 63% to 71%).** Repeat with
`./run.sh lerobot-benchmark runs/aloha/lerobot-act-yolo26n-80000st-s1000/ckpt_80000`.

| Same 500 seeds | Success | Only this run succeeds | Only the other succeeds | Exact paired p |
|---|---|---|---|---|
| Published ACT (ResNet18) | 415/500 (83.0%) | 42 | 120 | < 0.001 |
| Run 3 (this repo's policy, YOLO26n, 192x256) | 372/500 (74.4%) | 87 | 122 | 0.018 |

The published model is clearly better. This run also scored below run 3, so LeRobot's setup with larger images did not improve on our own policy.
The p-values cover the test episodes only, not the variation between training seeds.

**Failures:** of 163, the robot never lifted the cube in 86 and lifted it without completing the handover in 77. Run 3 had 85 and 43, so the
extra failures are in the handover, not the grasp.

**Not known:** why it is lower. Untested possibilities are the single stride-32 YOLO map, the 1e-5 learning rate for the YOLO weights, frozen
BatchNorm, and training differences between this Mac and an A100.

**Test setup check:** LeRobot's published weights, run in our simulator, scored 39/50 on seeds 1000 to 1049. Their own report has 38/50.

**Limits:** one seed, and the ResNet18 model was trained by LeRobot on other hardware. A strict encoder claim needs
a ResNet18 trained here with the same script (`ENCODERS=resnet18 ./run.sh lerobot-train`).

## 3. YOLO26n on cube transfer, 100,000 steps

**Status: finished** (23 December 2026; 2 h 28 min for training and the three 50-episode tests).

**Question:** how well does a YOLO26n policy do on cube transfer when properly trained?

| | |
|---|---|
| Command | `./run.sh full` |
| Records | [`results/runs/yolo26n-100k`](../results/runs/yolo26n-100k) |
| Machine | Apple M6, 16 GB, macOS 27.2.1, about 0.08 s per training step |
| Data | `lerobot/aloha_sim_transfer_cube_human`, all 50 demos |
| Settings | ACT head, batch 8, seed 0, CVAE padding mask on; the rest as in [MODEL.md](MODEL.md) |
| Checkpoints | every 5,000 steps |

| Step | Success | 95% interval | Mean max reward (of 4) |
|---|---|---|---|
| 25,000 | 31/50 (62%) | 48% to 74% | 2.84 |
| 50,000 | 30/50 (60%) | 46% to 72% | 2.84 |
| 100,000 | 35/50 (70%) | 56% to 81% | 3.08 |

**Main result: 372/500 (74.4%, interval 70% to 78%)** for the final model on seeds 1000 to 1499. Repeat with
`./run.sh benchmark runs/aloha/<run>/model`.

| Same 500 seeds | Success | 95% interval |
|---|---|---|
| LeRobot's published ACT, 80,000 steps ([model card](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human)) | 415/500 (83.0%) | 79% to 86% |
| This run | 372/500 (74.4%) | 70% to 78% |

Both succeed on 324 seeds, only ours on 48, only theirs on 91. A difference that lopsided is very unlikely to be chance, so the published ACT
is better here. Its score is as reported by LeRobot, not rerun on this machine.

**Failures:** of 128, the robot never lifted the cube in 85 and lifted it without completing the handover in 43. Grasping is the main weakness.
Low image resolution was a suspected cause; run 4 used larger images, changed other things too, and had just as many grasp failures.

**Limits:** one training seed. The published model also differs in size, image resolution and training settings, so the gap between the two scores
does not measure the effect of YOLO alone. If the best of several checkpoints is reported, say so, and retest it on new seeds.

## 2. Pilot: YOLO11n and ResNet18 on cube transfer, 5,000 steps

**Status: finished** (7 December 2026). Repeat with `./run.sh pilot`. Records:
[YOLO11n](../results/runs/pilot-yolo11n-5k), [ResNet18](../results/runs/pilot-resnet18-5k).

| Encoder | Success | 95% interval | Mean max reward | Policy size | Training time |
|---|---|---|---|---|---|
| YOLO11n | 4/10 | 17% to 69% | 2.0 | 13.4M | 627 s |
| ResNet18 | 2/10 | 6% to 51% | 0.9 | 22.5M | 940 s |

**Shows:** the pipeline works end to end, and the YOLO policy is smaller and trains faster.
**Does not show:** that YOLO is better. The intervals overlap heavily, with one seed and 10 episodes each.
**Note:** the CVAE padding mask was off, so these runs are not directly comparable with run 3. Training times are from a different
machine than the later runs.

## Planned

1. Train the ResNet18 comparison for run 4 with the same script.
2. Repeat the main runs with more training seeds.
