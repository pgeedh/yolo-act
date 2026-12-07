# yolo-act

An ACT-style robot policy (CVAE, action chunks, temporal ensembling) with a YOLO image encoder, in a single file: `vlam.py`.
The encoder is swappable (`resnet18` or any Ultralytics detection checkpoint) so the encoder is the only variable in a comparison.

Status: research in progress. Not yet validated against the published ACT reference.

- `vlam.py`: the policy (encoder, readout, CVAE, decoder, flow-matching head, temporal ensembling), plus a toy task.
- `benchmarks/aloha.py`: ALOHA sim transfer-cube benchmark (MuJoCo 4.0.1, RGB camera only).
- `STUDY.md`: the study protocol and hypotheses, written before the experiments.
- `runs/`: logs, metrics, loss curves and rollout videos from each run (checkpoints are not committed).

## Quick start
```
python -m venv .venv && .venv/bin/pip install torch torchvision ultralytics gym-aloha "mujoco==4.0.1" huggingface_hub pandas pyarrow opencv-python-headless matplotlib
.venv/bin/python benchmarks/aloha.py prep
.venv/bin/python benchmarks/aloha.py train --head act --encoder yolo11n.pt --steps 5000 --eval-episodes 10
```

## License
Not chosen yet. Importing `ultralytics` makes the combined work AGPL-3.0 in practice.
