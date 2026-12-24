"""
Package a trained run as a Hugging Face model repo: model card, final model, tested checkpoints, logs and results.
Builds a local folder in hf_export/; uploads only with --push.

  python benchmarks/export_hf.py --run runs/aloha/<run folder>
  python benchmarks/export_hf.py --run runs/aloha/<run folder> --push <user>/<repo> --private   # after `hf auth login`

Works for vlam.py policies (benchmarks/aloha.py) and for LeRobot's ACT (benchmarks/lerobot_act.py).
"""
import argparse
import glob
import json
import os
import shutil

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CODE = "https://github.com/pgeedh/yolo-act"
MODEL_FILES = ("config.json", "pytorch_model.pt")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


def cp(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({k / n:.1%}) | {lo:.0%} to {hi:.0%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoints", default="tested", help="'tested' (those evaluated during training), 'all', 'none', or steps such as 25000,50000")
    ap.add_argument("--push", default=None, help="Hugging Face repo id to upload to, e.g. user/yolo-act-aloha")
    ap.add_argument("--repo", default=None, help="repo id to write into the model card without uploading")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()

    run = a.run.rstrip("/")
    res, cfg = json.load(open(f"{run}/results.json")), json.load(open(f"{run}/config.json"))
    lerobot = res["head"] == "lerobot-act"
    final = f"{run}/ckpt_{res['steps']}" if lerobot else f"{run}/model"
    out = a.out or os.path.join(ROOT, "hf_export", os.path.basename(run))
    if os.path.exists(out) and os.listdir(out) and not os.path.exists(f"{out}/.yolo-act-export"):
        raise SystemExit(f"{out} exists and was not made by this script; choose another --out")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    open(f"{out}/.yolo-act-export", "w").close()

    for f in MODEL_FILES:  # at the repo root, so loading by repo id works
        cp(f"{final}/{f}", f"{out}/{f}")
    curve = res.get("eval_curve") or ({str(res["steps"]): res["eval"]} if res.get("eval") else {})
    saved = sorted(int(d.rsplit("_", 1)[1]) for d in glob.glob(f"{run}/ckpt_*"))
    want = {"all": saved, "none": [], "tested": [int(s) for s in curve]}.get(a.checkpoints)
    want = [int(s) for s in a.checkpoints.split(",")] if want is None else want
    steps = [s for s in saved if s in want and s != res["steps"]]
    for s in steps:
        for f in MODEL_FILES:
            cp(f"{run}/ckpt_{s}/{f}", f"{out}/checkpoints/step_{s}/{f}")
    for f in ("metrics.csv", "loss.png", "log.txt", "results.json"):
        if os.path.exists(f"{run}/{f}"):
            cp(f"{run}/{f}", f"{out}/training/{f}")
    cp(f"{run}/config.json", f"{out}/training/run_config.json")
    for v in sorted(glob.glob(f"{run}/eval_rollouts*.mp4")):
        cp(v, f"{out}/videos/{os.path.basename(v)}")
    preview = ""
    if os.path.exists(f"{run}/preview.gif"):  # made with scripts/record_video.py --out <run>/preview
        cp(f"{run}/preview.gif", f"{out}/videos/preview.gif")
        cp(f"{run}/preview.mp4", f"{out}/videos/preview.mp4")
        preview = "\n![The robot completing the task in three test episodes](videos/preview.gif)\n\n*The first three successful test episodes, side by side. PREVIEW_RATE*\n"
    cp(f"{ROOT}/LICENSE", f"{out}/LICENSE")
    if not lerobot:
        cp(f"{ROOT}/vlam.py", f"{out}/vlam.py")

    bench = sorted(glob.glob(f"{run}/benchmark-{os.path.basename(final)}-*/benchmark.json"), key=lambda f: -json.load(open(f))["episodes"])
    headline = "The final model has not been benchmarked on many episodes yet."
    if bench:
        b = json.load(open(bench[0])); ref = b.get("published_act_same_seeds")
        cp(bench[0], f"{out}/training/benchmark_{b['episodes']}.json")
        preview = preview.replace("PREVIEW_RATE", f"Over {b['episodes']} test episodes the model succeeds in {b['success_rate']:.0%}.")
        headline = f"| Model | Success | 95% interval |\n|---|---|---|\n| **This model** | {pct(b['successes'], b['episodes'])} |"
        if ref:
            headline += (f"\n| [LeRobot's published ACT](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human), same starting positions, "
                         f"as reported by LeRobot | {pct(ref['successes'], ref['episodes'])} |")
    charts = ""
    if bench and res.get("task", "transfer") == "transfer":
        for f in ("results.png", "outcomes.png"):
            cp(f"{ROOT}/docs/figures/{f}", f"{out}/figures/{f}")
        charts = "\n![Success rates of five models](figures/results.png)\n\n![How 500 test episodes ended](figures/outcomes.png)\n"
    rows = "\n".join(f"| {int(s):,} | {pct(round(e['success_rate'] * e['episodes']), e['episodes'])} |" for s, e in sorted(curve.items(), key=lambda kv: int(kv[0])))
    preview = preview.replace(" PREVIEW_RATE", "")
    videos = ""
    if a.repo or a.push:  # the video player needs full addresses
        base = f"https://huggingface.co/{a.repo or a.push}/resolve/main/videos"
        last = f"eval_rollouts_{res['steps']}.mp4"
        items = [("Three successful episodes", "preview.mp4")] if preview else []
        items += [("The first two test episodes of the final model, whatever the outcome", last)] if os.path.exists(f"{out}/videos/{last}") else []
        videos = "## Videos\n\n" + "\n\n".join(f'**{t}**\n\n<video controls muted width="640" src="{base}/{f}"></video>' for t, f in items) + "\n\n" if items else ""
    task = res.get("task", "transfer")
    data = {"transfer": "lerobot/aloha_sim_transfer_cube_human", "insertion": "lerobot/aloha_sim_insertion_human"}[task]
    enc, p = res["encoder"], res["params"]
    if lerobot:
        title = f"LeRobot's ACT with a {enc.split('.')[0]} image encoder"
        about = ("LeRobot's unmodified ACT (0.4.4), with its ResNet18 backbone replaced by the pretrained YOLO backbone and neck."
                 if not enc.startswith("resnet") else "LeRobot's unmodified ACT (0.4.4), trained with the yolo-act scripts.")
        size, train, lr = "480 x 640", cfg, "1e-5"
        use = f"""```
git clone {CODE} && cd yolo-act
./run.sh lerobot-setup
./run.sh lerobot-benchmark REPO_ID
```"""
    else:
        m, train = cfg["model"], cfg["train"]
        title = f"YOLO-Act: {enc.split('.')[0]} robot policy"
        about = "An ACT-style policy in one file (`vlam.py`): the image encoder's features go to a transformer that predicts the next 100 joint commands."
        size, lr = f"{m['image_hw'][0]} x {m['image_hw'][1]}", f"{train['lr']} (encoder x {train['enc_lr_mult']}), cosine decay"
        use = f"""```python
import sys
from huggingface_hub import snapshot_download
path = snapshot_download("REPO_ID"); sys.path.insert(0, path)
from vlam import VLAMPolicy                      # needs torch and ultralytics
policy = VLAMPolicy.from_pretrained(path)        # or subfolder="checkpoints/step_<N>"
```

To test it in the simulator:

```
git clone {CODE} && cd yolo-act
./run.sh setup
./run.sh eval REPO_ID        # 50 episodes; `benchmark` runs 500
```"""
    use = use.replace("REPO_ID", a.repo or a.push or "<user>/<repo>")
    earlier = f"Earlier checkpoints are in `checkpoints/`: steps {', '.join(f'{s:,}' for s in steps)}." if steps else ""
    card = f"""---
license: agpl-3.0
library_name: pytorch
pipeline_tag: robotics
datasets:
- {data}
tags:
- robotics
- imitation-learning
- act
- yolo
- ultralytics
- aloha
- mujoco
---

# {title}

{about}
{preview}
Task: ALOHA simulation, {'two arms hand over a cube' if task == 'transfer' else 'two arms insert a peg'}, one RGB camera. Code, comparisons and full experiment log: {CODE}

## Results

{headline}
{charts}
Tests during training, for tracking progress:

| Training steps | Success | 95% interval |
|---|---|---|
{rows}

{videos}## Use

{use}

{earlier}

## Details

| | |
|---|---|
| Encoder | {enc}, pretrained; {p['encoder'] / 1e6:.1f}M parameters |
| Whole policy | {p['total'] / 1e6:.1f}M parameters |
| Input | one RGB image, {size}, and 14 joint positions |
| Output | the next 100 joint-position targets for both arms |
| Data | [`{data}`](https://huggingface.co/datasets/{data}), 50 human demonstrations (MIT) |
| Training | {res['steps']:,} steps, batch {res['batch']}, AdamW, learning rate {lr}, seed {res['seed']}, {res['train_seconds'] / 3600:.1f} h on `{res['device']}` |

## Limits

Simulation only, one task and one training seed. Not tested on a real robot. `videos/` shows the first two test episodes at each checkpoint, not a
selection of good ones; `preview` files show successes only.

## Credits and license

{'The image encoder is [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO with its pretrained COCO weights. ' if not enc.startswith('resnet') else ''}The method is [ACT](https://github.com/tonyzhaozh/act); the
data and simulator come from [LeRobot](https://github.com/huggingface/lerobot). Independent project, not affiliated with these teams.

License: AGPL-3.0, following `ultralytics`.
"""
    open(f"{out}/README.md", "w").write(card)
    os.remove(f"{out}/.yolo-act-export") if a.push else None
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs) / 1e6
    print(f"built {os.path.relpath(out)}  ({size:.0f} MB, {len(steps)} earlier checkpoints)")

    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, repo_type="model", private=a.private, exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=a.push, repo_type="model")
        open(f"{out}/.yolo-act-export", "w").close()
        print(f"uploaded to https://huggingface.co/{a.push}")


if __name__ == "__main__":
    main()
