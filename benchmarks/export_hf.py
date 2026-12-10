"""
Package a finished run as a Hugging Face model repo: model card, final model, a checkpoint per saved step,
training logs, evaluation results and rollout videos. Builds a local folder; uploads only with --push.

  python benchmarks/export_hf.py --run runs/aloha/<run folder>
  python benchmarks/export_hf.py --run runs/aloha/<run folder> --push <user>/<repo> --private   # after `hf auth login`

Load a published checkpoint:
  p = snapshot_download("<user>/<repo>"); sys.path.insert(0, p)
  from vlam import VLAMPolicy
  VLAMPolicy.from_pretrained(p)                                          # final model
  VLAMPolicy.from_pretrained(p, subfolder="checkpoints/step_25000")      # an earlier checkpoint
"""
import argparse
import glob
import json
import math
import os
import shutil

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cp(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--push", default=None, help="Hugging Face repo id to upload to, e.g. user/yolo-act-aloha")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()

    run = a.run.rstrip("/")
    res = json.load(open(f"{run}/results.json"))
    runcfg = json.load(open(f"{run}/config.json"))
    out = a.out or os.path.join(ROOT, "hf_export", os.path.basename(run))
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)

    # final model at the repo root, so from_pretrained(repo) works
    for f in ("config.json", "pytorch_model.pt"):
        cp(f"{run}/model/{f}", f"{out}/{f}")
    steps = []
    for d in sorted(glob.glob(f"{run}/ckpt_*"), key=lambda p: int(p.rsplit("_", 1)[1])):
        s = int(d.rsplit("_", 1)[1]); steps.append(s)
        for f in ("config.json", "pytorch_model.pt"):
            cp(f"{d}/{f}", f"{out}/checkpoints/step_{s}/{f}")
    # training artifacts
    for f, dst in (("metrics.csv", "training/metrics.csv"), ("loss.png", "training/loss.png"),
                   ("log.txt", "training/log.txt"), ("config.json", "training/run_config.json"),
                   ("results.json", "training/results.json")):
        if os.path.exists(f"{run}/{f}"):
            cp(f"{run}/{f}", f"{out}/{dst}")
    vids = sorted(glob.glob(f"{run}/eval_rollouts*.mp4") + glob.glob(f"{run}/eval_rollouts*.gif"))
    for v in vids:
        cp(v, f"{out}/videos/{os.path.basename(v)}")
    cp(f"{ROOT}/vlam.py", f"{out}/vlam.py")
    cp(f"{ROOT}/benchmarks/aloha.py", f"{out}/benchmarks/aloha.py")

    # evaluation table
    curve = res.get("eval_curve") or ({str(res.get("steps")): res["eval"]} if res.get("eval") else {})
    rows = []
    for s, e in sorted(curve.items(), key=lambda kv: int(kv[0])):
        n = e["episodes"]; k = round(e["success_rate"] * n); lo, hi = wilson(k, n)
        rows.append(f"| {int(s):,} | {n} | {k}/{n} ({e['success_rate']:.0%}) | {lo:.0%} – {hi:.0%} | {e['mean_max_reward']:.2f} |")
    table = ("| Training steps | Episodes | Success | 95% CI (Wilson) | Mean max reward (of 4) |\n|---|---|---|---|---|\n" + "\n".join(rows)) if rows else "No evaluation recorded for this run."
    m = runcfg["model"]; t = runcfg["train"]; p = res["params"]
    mujoco = next((e.get("mujoco") for e in curve.values() if e.get("mujoco")), "4.0.1")
    ck = "".join(f"- `checkpoints/step_{s}/`\n" for s in steps) or "- (final model only)\n"
    card = f"""---
pipeline_tag: robotics
tags:
- robotics
- imitation-learning
- action-chunking
- yolo
- aloha
- mujoco
---

# yolo-act: {m['head'].upper()} policy with a {m['encoder']} image encoder (ALOHA sim transfer cube)

An ACT-style policy (CVAE, transformer decoder, action chunks, temporal ensembling) in a single file (`vlam.py`).
The image encoder is a swappable backbone; this run uses **{m['encoder']}** ({'pretrained' if m['pretrained_encoder'] else 'random init'}).

**Status: research in progress.** Numbers below come from this run only (one seed). They have not yet been validated against the
published ACT reference, and the encoder comparison is not yet statistically established.

## Results

{table}

Task: ALOHA sim transfer cube, RGB `top` camera only, MuJoCo {mujoco}. Success is the environment's `is_success` flag.
Episode seeds are identical across checkpoints and across encoders (seeds 1000 and up).

## Model

| | |
|---|---|
| Encoder | {m['encoder']} ({'pretrained' if m['pretrained_encoder'] else 'random init'}), readout `{m['readout']}` |
| Head | {m['head']} (CVAE latent {m['latent_dim']}, KL weight {m['kl_weight']}) |
| Chunk length | {m['horizon']} |
| Parameters | {p['total']/1e6:.1f}M total, {p['encoder']/1e6:.1f}M encoder |
| Input | one RGB camera resized to {m['image_hw'][0]}x{m['image_hw'][1]}, 14-d joint state |
| Output | {m['horizon']} x 14 joint-position actions |

## Training

Data: `lerobot/aloha_sim_transfer_cube_human` (50 human demos, MIT). {res['steps']:,} steps, batch {res['batch']}, AdamW,
lr {t['lr']} (encoder x{t['enc_lr_mult']}), cosine schedule, seed {res['seed']}, device `{res['device']}`, {res['train_seconds']/3600:.1f} h.
Loss curve: `training/loss.png`; per-step loss: `training/metrics.csv`; full config: `training/run_config.json`.

## Checkpoints

The repo root holds the final model. Earlier checkpoints:

{ck}
## Load

```python
import sys
from huggingface_hub import snapshot_download
p = snapshot_download("<user>/<repo>"); sys.path.insert(0, p)
from vlam import VLAMPolicy
policy = VLAMPolicy.from_pretrained(p)                                      # final model
policy = VLAMPolicy.from_pretrained(p, subfolder="checkpoints/step_25000")  # an earlier checkpoint
```

Requires `torch`, `ultralytics` (and `torchvision` for ResNet encoders). Evaluation: `benchmarks/aloha.py eval --ckpt <dir>`.

## Limitations

Simulation only, one seed, short training relative to published ACT runs, lower image resolution (192x256 vs 480x640).
Rollout videos in `videos/` show the first two evaluation episodes of each checkpoint; they are not cherry-picked.

## License

Not chosen yet. Importing `ultralytics` makes the combined work AGPL-3.0 in practice.
"""
    open(f"{out}/README.md", "w").write(card)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs) / 1e6
    print(f"built {out}  ({size:.0f} MB, {len(steps)} checkpoints, {len(vids)} video files)")

    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, repo_type="model", private=a.private, exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=a.push, repo_type="model")
        print(f"uploaded to https://huggingface.co/{a.push}")


if __name__ == "__main__":
    main()
