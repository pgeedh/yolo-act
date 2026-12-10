# yolo-act

An ACT-style robot policy (CVAE, action chunks, temporal ensembling) whose image encoder is swappable: a YOLO backbone and neck
from Ultralytics, or the usual ResNet18. The whole algorithm is one file, `vlam.py`. The question this repo studies:

> Do detection-pretrained encoders help compact robot policies, compared with the ResNet18 that ACT and Diffusion Policy use?

**Status: research in progress.** The pipeline works end to end and a first pilot exists. Nothing here is yet validated against
the published ACT reference, and no encoder comparison is statistically established. See [docs/STUDY.md](docs/STUDY.md) for the
hypotheses, written before the experiments.

![Architecture](docs/figures/architecture.svg)

## Pilot result (read the caveats)

ALOHA sim transfer cube, RGB camera only, MuJoCo 4.0.1, 5,000 training steps, one seed, 10 evaluation episodes.

| Encoder | Parameters | Train time (M2) | Success | 95% CI | Mean max reward (of 4) |
|---|---|---|---|---|---|
| YOLO11n (COCO) | 13.4M | 627 s | 4/10 | 17% – 69% | 2.0 |
| ResNet18 (ImageNet) | 22.5M | 940 s | 2/10 | 6% – 51% | 0.9 |

The intervals overlap heavily, so this does not show that YOLO11n is better. It shows the pipeline works and that YOLO11n trains
faster with fewer parameters on this machine. The 100,000-step learning-curve runs are in progress; see
[results/summary.md](results/summary.md) (generated) for whatever has finished.

## Repository layout

| Path | What it is |
|---|---|
| `vlam.py` | The algorithm: encoders, readouts, CVAE, decoder, flow-matching head, temporal ensembling, toy task |
| `benchmarks/aloha.py` | ALOHA sim data prep, training, evaluation in MuJoCo |
| `benchmarks/export_hf.py` | Package a run as a Hugging Face model repo |
| `scripts/` | `setup.sh`, `reproduce_gate0.sh`, `summarize_results.py` |
| `tests/` | CPU checks (shapes, losses, save and load, padding mask, temporal ensembling) |
| `docs/STUDY.md` | Study protocol and hypotheses |
| `docs/REPRODUCE.md` | Step-by-step reproduction with measured compute |
| `docs/figures/` | Architecture and study-loop diagrams |
| `results/` | Generated summary tables |
| `runs/` | Per-run logs, metrics, loss curves, videos (checkpoints are not committed) |
| `paper/` | LaTeX source, to be written after the runs finish |

## Quick start
```
scripts/setup.sh
.venv/bin/python -m pytest -q tests
.venv/bin/python benchmarks/aloha.py prep
.venv/bin/python benchmarks/aloha.py train --head act --encoder yolo11n.pt --steps 5000 --eval-episodes 10
```
Swap the encoder with `--encoder resnet18`. Everything else stays identical. Details and timings: [docs/REPRODUCE.md](docs/REPRODUCE.md).

```python
from vlam import VLAMPolicy, VLAMConfig
policy = VLAMPolicy(VLAMConfig(encoder="yolo11n.pt", head="act", state_dim=14, action_dim=14, horizon=100, image_hw=(192, 256)))
actions = policy.predict(images, ["transfer the cube"], state)   # [B, 100, 14]
```

## Roadmap
1. 100,000-step learning curves for both encoders, evaluated at 25k, 50k and 100k steps.
2. Reproduce the published LeRobot ACT reference and compare our ResNet18 implementation against it (Gate 0).
3. Multiple seeds, random-init controls to separate pretraining from architecture, and YOLO11s for a size-matched comparison.
4. Multimodal inputs (depth, tactile, proprioception) behind per-modality tokenizers.
5. Paper.

## Citing
See `CITATION.cff`.

## License
Not chosen yet. Importing `ultralytics` makes the combined work AGPL-3.0 in practice; pick a license before making the repo public.
