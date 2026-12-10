# Ultralytics VLAM: a fast policy stack on a YOLO vision encoder (planning draft v2)

## 1. The idea (revised)

Not "a VLM that outputs actions". Instead: **use the Ultralytics model as the learned visual encoder, and build a better/faster policy algorithm on top**, in the family of ACT, Diffusion Policy, pi0 and GR00T N1.

Those policies mostly use heavy, generic encoders (ResNet18 in ACT/DP, SigLIP/Eagle VLM in pi0/GR00T). Ultralytics' edge is a backbone that is small, fast, trained for localization, and exportable (TensorRT/ONNX/CoreML). Hypothesis to test, not assume:

> A YOLO backbone gives equal or better manipulation success than ResNet18/ViT encoders at a fraction of the latency, because it was trained to localize objects, which is what manipulation needs.

## 2. Architecture

```
RGB (multi-cam) ─▶ YOLO backbone+neck (P3/P4/P5 feature maps)  ◀─ pretrained, optionally fine-tuned
                         │  spatial tokens (+ optional detection/mask tokens from YOLOE)
text instruction ─▶ MobileCLIP text encoder (same one YOLOE uses) ─▶ language embedding
proprioception  ─▶ MLP
                         ▼
              Fusion: FiLM or cross-attention (language -> vision tokens)
                         ▼
              Action head (pluggable):
                 • ACT        (CVAE transformer, 1 forward pass)
                 • Diffusion  (DDIM, 4-10 steps)
                 • Flow matching DiT (GR00T / pi0 style, 1-4 steps)   <- main bet
                         ▼
              Action chunk (H x action_dim) -> temporal ensembling -> robot
```

Key contributions to try ("better and faster"):
1. **YOLO backbone as the shared encoder** across all three heads (clean ablation vs ResNet18/SigLIP).
2. **Few-step flow matching head** (1-4 steps) with action chunking, targeting >100 Hz control on a laptop GPU / Jetson.
3. **Detection-aware tokens**: feed YOLOE box/mask embeddings as extra tokens so the policy knows which object the words refer to.
4. **Deployment first**: one `export()` to TensorRT/ONNX for the full policy, async inference (predict next chunk while executing the current one).
5. **Auxiliary detection loss** during policy training to keep the encoder grounded (cheap, optional).

## 3. Baselines and benchmarks
- Baselines: ACT, Diffusion Policy, SmolVLA, pi0 (via LeRobot, Apache-2.0), GR00T N1.5 if weights allow.
- Benchmarks: LIBERO, ManiSkill, ALOHA sim (insertion/transfer), real SO-100 arm via LeRobot.
- Metrics: success rate, inference latency (ms), control Hz, params, training GPU-hours, data efficiency (success vs number of demos).
- Core ablation table: {ResNet18, SigLIP, YOLO11n/s/m} x {ACT, Diffusion, Flow}.

## 4. Repo layout

```
ultralytics-vlam/
  vlam/
    encoders/   # YOLO backbone wrapper (multi-scale feature extraction), baselines
    language/   # MobileCLIP text, conditioning (FiLM / cross-attn)
    heads/      # act.py  diffusion.py  flow.py
    policy.py   # VLAMPolicy: encoder + fusion + head
    data/       # LeRobotDataset adapter, augmentations
    train/      # trainer (Ultralytics-style yaml configs)
    envs/       # LIBERO, ManiSkill, ALOHA, real robot
    export/     # ONNX / TensorRT / CoreML
  configs/  examples/  tests/  docs/
```

API:
```python
from vlam import VLAMPolicy
policy = VLAMPolicy("yolo11s.pt", head="flow")   # encoder weights + head type
policy.train(data="lerobot/so100_pickplace", epochs=100)
actions = policy.predict(images, "pick up the red cup", state)
policy.export(format="engine")
```

## 5. Phases

| Phase | Goal | Exit criteria |
|---|---|---|
| 0 | Encoder spike | Extract YOLO11 P3-P5 features; drop into LeRobot ACT in place of ResNet18; trains on one sim task |
| 1 | ACT + YOLO | Matches ACT-ResNet18 success on ALOHA sim, with latency numbers |
| 2 | Flow-matching head | 1-4 step sampling, beats Diffusion Policy latency at similar success |
| 3 | Language conditioning | Multi-task LIBERO, text-conditioned |
| 4 | Detection-aware tokens + aux loss | Ablation shows gain (or we drop it honestly) |
| 5 | Export + real robot | TensorRT policy runs SO-100 at target Hz; demo video |
| 6 | Release | Docs, pretrained `vlam-n/s/m`, paper-style benchmark table |

Phase 0 and 1 decide whether the whole idea holds. If YOLO features don't match ResNet18 at equal training budget, we find out in days, not months.

## 6. Risks / open questions
- YOLO features are trained for classification of a fixed class set; they may lack the fine geometry or global context ACT/DP exploit. Mitigation: use neck features at multiple scales, fine-tune end to end, add the aux loss.
- "Better" needs fair comparisons: same data, same augmentations, multiple seeds. Real-robot results are noisy.
- Language grounding beyond nouns (verbs, spatial relations) is not solved by the text encoder alone; a larger LM may be needed for long-horizon tasks. Keep v0.1 to short imperative commands.
- Data: pretraining a generalist like GR00T needs large cross-embodiment data (Open X-Embodiment, etc.). v0.1 should be single-embodiment, fine-tuned per task.
- Licensing: Ultralytics/YOLOE are AGPL-3.0; LeRobot is Apache-2.0; check each dataset and weight (e.g. gated SAM 3) before release. Ultralytics picks the repo license, dependencies constrain it.

## 7. Next steps
1. Phase 0 spike (can start now): feature-extraction wrapper plus LeRobot ACT with a YOLO11 encoder.
2. Choose first benchmark (recommend ALOHA sim insertion/transfer: well-known ACT numbers to compare against).
3. Confirm GPU budget and whether a real arm (SO-100) is available.
