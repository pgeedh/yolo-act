# Do detection-pretrained encoders help compact robot policies?

Status: protocol draft, written BEFORE running experiments. Do not edit hypotheses after seeing results;
log deviations in a "Deviations" section at the bottom.

## 1. Question
Holding the policy, data and training budget fixed, does swapping the visual encoder for a YOLO
(detection-pretrained, Ultralytics) backbone change task success, data efficiency or latency
compared with the standard ResNet18 / random-init encoders used by ACT and Diffusion Policy?

Why it is open: CoRP reports an ImageNet-pretrained ResNet-34 scoring below a random-init one on LIBERO;
DINOv3-DP and Sim2Real studies show encoder choice matters with no consistent winner. No study found
that tests a detection-pretrained (YOLO) encoder inside ACT/DP/flow policies. (Literature check was
snippet-level; redo a proper pass before submission.)

## 2. Hypotheses (fixed in advance)
- H1 (success): YOLO11n/s with COCO pretraining >= ResNet18 (ImageNet) on success rate at equal steps.
- H2 (pretraining): COCO-pretrained YOLO > random-init YOLO of the same architecture.
  (This isolates "detection pretraining" from "architecture". It is the core scientific question.)
- H3 (data efficiency): the H2 gap grows as demos shrink (10% / 25% / 50% / 100%).
- H4 (cost): YOLO11n has lower latency and params than ResNet18 at equal success.
- Null results on H1-H3 are reported with the same prominence as positive ones.

## 3. Design

Encoders (the only independent variable):
| ID | Encoder | Init | Params |
|---|---|---|---|
| E1 | ResNet18 | random | ~11M |
| E2 | ResNet18 | ImageNet | ~11M |
| E3 | YOLO11n backbone+neck | random | ~2M |
| E4 | YOLO11n backbone+neck | COCO | ~2M |
| E5 | YOLO11s backbone+neck | COCO | ~9M |
| E6 (optional) | DINOv2-S | self-sup | ~22M |

Confounds to control:
- Architecture vs pretraining: E3 vs E4 and E1 vs E2 are the clean pretraining contrasts.
- Size: E3/E4 are smaller than ResNet18; E5 roughly size-matched.
- Feature pooling: same readout for all encoders (spatial softmax AND adaptive-pool tokens, both run).
- Normalisation: BatchNorm frozen vs GroupNorm swap, reported as a factor.
- Fine-tune vs frozen, and encoder LR multiplier {1.0, 0.1}: small, identical sweep for every encoder.
- Input resolution identical; augmentation identical; same optimizer/schedule; same number of gradient steps.

Policies (held fixed): ACT-style one-shot head and flow-matching head (both from vlam.py decoder,
validated against LeRobot's reference ACT/DP on E2 before trusting any comparison).

Benchmarks, in order (stop early if the gate fails):
1. Gate: PushT (lerobot/pusht, 206 demos, 96x96). Runs on the M2 laptop. Metric: success rate and max coverage.
2. ALOHA sim insertion / transfer-cube (ACT's home benchmark).
3. LIBERO subset (rented GPU), to compare against SmolVLA / pi0 style numbers.

Simulator: MuJoCo 4.0.1 pinned for MuJoCo-based benchmarks (ALOHA onward). The laptop currently has 3.4.0 installed,
so upgrade in a clean venv and confirm gym-aloha / LIBERO dependencies accept 4.0.1 before the first run. PushT
(gate) uses pymunk physics, not MuJoCo, as far as I know; verify.

Protocol:
- >= 5 seeds per cell for PushT (cheap), >= 3 elsewhere.
- >= 50 evaluation episodes per seed; report mean and 95% bootstrap CI over seeds, not over episodes.
- Pairwise comparisons: paired by seed, report effect size, no "significant" claim without the CI excluding 0.
- Report latency (ms/chunk) on M2/MPS and one CUDA GPU, batch 1, warm, with sync. Report params and FLOPs.
- Report all runs, including failed/diverged ones. Tuning budget equal across encoders.

## 3b. Gate 0: reproduce the published reference before comparing anything
Reference: LeRobot ACT on lerobot/aloha_sim_transfer_cube_human, 100,000 steps, batch 8, reported 87.6% over 500
episodes (68.0% for the original-repo checkpoint evaluated in LeRobot). Source: the lerobot/act_aloha_sim_transfer_cube_human
model card. Their success criterion may differ from ours; record exactly how each is scored.
1. Run LeRobot's reference ACT (separate venv, MuJoCo 4.0.1) with its default config on this machine and on the same
   eval seeds. Report its success next to the published figure. If it cannot reproduce the published range, stop and
   debug the environment before anything else.
2. Run our implementation with ResNet18 and an ACT head with the same data, steps, batch and eval seeds.
   If it lands far from the LeRobot result, fix our implementation (bug or config) before testing YOLO.
3. Only then run YOLO11n/s variants. Compare ours-vs-ours for the encoder question, and ours-vs-LeRobot only as validation.
Checkpoints every 25k steps; evaluate 25k/50k/100k on 50+ episodes to get a learning curve, not a single number.

## 4. Gate criterion (decides whether to continue)
After PushT: if E4 is not within 1 CI of E2 on success AND not clearly cheaper, stop and write the
negative result. If E4 >= E3 by a clear margin, proceed to benchmarks 2 and 3.

## 5. Out of scope for this study (separate follow-ups)
- Done/termination head (crowded: SeqVLA, SEES, CycleVLA, StreamVLA). Possible Study 2 only if it is computed
  from detection tokens and beats those heads on premature-stop / overrun metrics.
- Language conditioning and generalist VLA comparison with pi0/pi0.5.

## 6. Deliverables
- Single-file reference implementation (vlam.py, encoder-swappable) + exact configs + seeds.
- Results table + CIs, plus raw per-seed logs, released on Hugging Face with a model/dataset card.
- Honest limitations: sim-only, small tasks, one codebase, short training budgets.

## 7. Compute and timeline (M2, 8 GB RAM, MPS)
- PushT: small enough locally; expect hours per run, so 6 encoders x 5 seeds x 2 heads is the bottleneck.
  Likely needs a rented GPU or a trimmed grid (drop E5/E6 until the gate passes).
- Week 1: install LeRobot + gym-pusht; reproduce reference ACT/DP on E2 to validate the pipeline.
- Week 2: wire encoders E1-E4 into the harness; run the gate.
- Week 3+: depends on the gate.

## Deviations
- 2026-12-07: ran an ALOHA pilot before the PushT gate, with 10 evaluation episodes instead of the 50 required above.
- 2026-12-23: the first long run uses YOLO26n, which is newer than the YOLO11 models listed in section 3.
- 2026-12-23: the long run started before Gate 0 was done. LeRobot's published result is used as the reference for now; its weights have not been
  rerun here, and our ResNet18 policy has not been trained at this length. No claim about the encoder can be made until that is done.
- 2026-12-23: correction to section 3b. The model card reports 83.0% over 500 episodes for a checkpoint at 80,000 steps, not 87.6% at 100,000.
- 2026-12-24: LeRobot's published weights were run in our simulator for 50 episodes: 39 successes, against 38 in their own report. A full 500-episode
  rerun and our own ResNet18 training are still open.
- 2026-12-24: added a run outside the plan, LeRobot's ACT with a YOLO26n encoder (run 4 in the experiment log). It scored 337/500, below the
  published 415/500.
