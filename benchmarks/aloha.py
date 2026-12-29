"""
ALOHA sim transfer-cube benchmark (the ACT paper's task) for vlam.py. RGB camera only, MuJoCo physics.

  python benchmarks/aloha.py prep                          # download 70 MB dataset, decode frames to a local cache
  python benchmarks/aloha.py train --head act --steps 2000 --eval-episodes 5
  python benchmarks/aloha.py train --encoder resnet18 ...  # baseline encoder, everything else identical
  python benchmarks/aloha.py eval --ckpt runs/aloha/<run>/model --episodes 50

Data: lerobot/aloha_sim_transfer_cube_human (MIT), 50 human demos, 400 steps each, 14-d state and action.
Success = the environment's own is_success flag (reward 4 of 4). Every run writes its own folder under runs/aloha.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict

os.environ.setdefault("MUJOCO_GL", "glfw")  # macOS offscreen rendering
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vlam import ChunkRunner, VLAMConfig, VLAMPolicy, _device, _write_video  # noqa: E402

TASKS = {  # name: (dataset, gym env, instruction, max episode steps = demo length, cache subfolder)
    "transfer": ("lerobot/aloha_sim_transfer_cube_human", "gym_aloha/AlohaTransferCube-v0", "transfer the cube", 400, ""),
    "insertion": ("lerobot/aloha_sim_insertion_human", "gym_aloha/AlohaInsertion-v0", "insert the peg into the socket", 500, "insertion"),
}
H, W = 192, 256  # camera resolution fed to the policy (both multiples of 32); the sim renders 480x640
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def set_task(name):
    global REPO, ENV, TASK, MAX_STEPS, CACHE
    REPO, ENV, TASK, MAX_STEPS, sub = TASKS[name]
    CACHE = os.path.join(DATA, sub) if sub else DATA


set_task("transfer")


def ffmpeg_exe():
    """System ffmpeg if installed, else the binary bundled with imageio-ffmpeg."""
    import shutil
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ----------------------------------------------------------------------------- data
def prep(a):
    ready = os.path.join(CACHE, "READY")
    if os.path.exists(ready):
        print(f"data already prepared in {CACHE}")
        return
    import pandas as pd
    from huggingface_hub import snapshot_download

    root = snapshot_download(REPO, repo_type="dataset")
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/chunk-*/file-*.parquet"))])
    df = df.sort_values("index").reset_index(drop=True)
    n = len(df)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "tabular.npz"),
             states=np.stack(df["observation.state"].to_numpy()).astype(np.float32),
             actions=np.stack(df["action"].to_numpy()).astype(np.float32),
             episode=df["episode_index"].to_numpy().astype(np.int64))
    frames = np.lib.format.open_memmap(os.path.join(CACHE, "frames.npy"), mode="w+", dtype=np.uint8, shape=(n, H, W, 3))
    i = 0
    for v in sorted(glob.glob(f"{root}/videos/observation.images.top/chunk-*/file-*.mp4")):
        cmd = [ffmpeg_exe(), "-v", "error", "-i", v, "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        while i < n:
            buf = p.stdout.read(H * W * 3)
            if len(buf) < H * W * 3:
                break
            frames[i] = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            i += 1
        p.stdout.close(); p.wait()
    frames.flush()
    assert i == n, f"decoded {i} frames but the table has {n} rows; frame/row alignment is unverified"
    open(ready, "w").write(REPO + "\n")  # written last, so an interrupted prep is redone
    print(f"prepared {n} frames, {int(df['episode_index'].nunique())} episodes -> {CACHE}")


class Aloha:
    def __init__(self, horizon):
        t = np.load(os.path.join(CACHE, "tabular.npz"))
        self.states, self.actions, self.ep = t["states"], t["actions"], t["episode"]
        self.frames = np.load(os.path.join(CACHE, "frames.npy"), mmap_mode="r")
        self.n, self.h = len(self.ep), horizon
        last = np.zeros(self.n, dtype=np.int64)  # index of the last row of each row's episode
        for e in np.unique(self.ep):
            idx = np.where(self.ep == e)[0]
            last[idx] = idx.max()
        self.last = last

    def batch(self, B, rng, device):
        i = rng.integers(0, self.n, B)
        j = i[:, None] + np.arange(self.h)[None]
        pad = j > self.last[i][:, None]
        j = np.minimum(j, self.last[i][:, None])
        img = torch.from_numpy(np.stack([self.frames[k] for k in i])).permute(0, 3, 1, 2).float().div_(255)
        return dict(images=img[:, None].to(device), text=[TASK] * B,
                    state=torch.from_numpy(self.states[i]).to(device),
                    actions=torch.from_numpy(self.actions[j]).to(device), pad=torch.from_numpy(pad).to(device))


# ----------------------------------------------------------------------------- evaluation in MuJoCo
@torch.no_grad()
def evaluate(policy, episodes, seed, run, query_every=1, flow_steps=4, videos=2, log=print, tag="eval_rollouts"):
    import cv2
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from PIL import Image, ImageDraw

    dev = policy.device
    env = gym.make(ENV, obs_type="pixels_agent_pos", max_episode_steps=MAX_STEPS)
    runner = ChunkRunner(policy, m=0.01, query_every=query_every, steps=flow_steps)
    res, vid, t0 = [], [], time.time()
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        runner.reset()
        best, ok, frames, step = 0.0, False, [], 0
        while True:
            img = cv2.resize(obs["pixels"]["top"], (W, H), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255)[None, None].to(dev)
            s = torch.from_numpy(obs["agent_pos"]).float()[None].to(dev)
            act = runner(x, [TASK], s).numpy()
            obs, r, term, trunc, info = env.step(act)
            best, ok, step = max(best, float(r)), ok or bool(info.get("is_success")), step + 1
            if ep < videos and step % 2 == 0:
                f = Image.fromarray(cv2.resize(obs["pixels"]["top"], (320, 240), interpolation=cv2.INTER_AREA))
                ImageDraw.Draw(f).text((6, 6), f"ep {ep}  step {step}  reward {best:.0f}/4  {'SUCCESS' if ok else ''}", fill=(255, 255, 255))
                frames.append(f)
            if term or trunc:
                break
        res.append(dict(episode=ep, max_reward=best, success=ok, steps=step))
        vid += frames + frames[-1:] * 6 if frames else []
        log(f"episode {ep}: max reward {best:.0f}/4  success {ok}  ({time.time() - t0:.0f}s)")
    out = dict(episodes=episodes, success_rate=float(np.mean([r["success"] for r in res])),
               mean_max_reward=float(np.mean([r["max_reward"] for r in res])), per_episode=res,
               query_every=query_every, flow_steps=flow_steps, seed=seed, mujoco=__import__("mujoco").__version__)
    if vid:
        log("videos: " + ", ".join(_write_video(vid, os.path.join(run, tag), fps=25)))
    return out


# ----------------------------------------------------------------------------- commands
def make_run(a, cfg):
    init = "pretrained" if cfg.pretrained_encoder else "random"
    task = "" if a.task == "transfer" else a.task + "-"
    name = f"{task}{cfg.head}-{os.path.basename(cfg.encoder).split('.')[0]}-{cfg.readout}{a.p3_pool}{'-fuse' if cfg.seg_fuse else ''}-{init}-{a.steps}st-s{a.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    run = a.resume or os.path.join(a.out, name)
    os.makedirs(run, exist_ok=True)
    open(os.path.join(run, "config.json"), "w").write(json.dumps(dict(model=asdict(cfg), train=vars(a)), indent=2, default=str))
    logf = open(os.path.join(run, "log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    return run, log


def train(a):
    dev = a.device or _device()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    cfg = VLAMConfig(encoder=a.encoder, pretrained_encoder=a.pretrained, readout=a.readout, head=a.head,
                     horizon=a.horizon, state_dim=14, action_dim=14, num_cams=1, image_hw=(H, W), dec_layers=a.dec_layers,
                     cvae_mask_pad=a.cvae_mask_pad, seg_fuse=a.seg_fuse, **({} if not a.p3_pool else dict(pool=(tuple(int(x) for x in a.p3_pool.split("x")), 4, 2))))
    data = Aloha(a.horizon)
    m = VLAMPolicy(cfg).to(dev)
    m.set_stats(torch.from_numpy(data.actions), torch.from_numpy(data.states))
    run, log = make_run(a, cfg)
    enc = list(m.vision.enc.parameters())
    rest = [p for n, p in m.named_parameters() if not n.startswith("vision.enc.")]
    lrs = [a.lr * a.enc_lr_mult, a.lr]
    opt = torch.optim.AdamW([dict(params=enc, lr=lrs[0]), dict(params=rest, lr=lrs[1])], weight_decay=1e-4)
    warm = min(100, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
    log(f"run folder: {run}\ndevice={dev} head={cfg.head} encoder={cfg.encoder} readout={cfg.readout} params={m.num_params()}")
    m.train()
    losses, curve, start, t0 = [], {}, 1, time.time()
    rp = os.path.join(run, "resume.pt")
    if a.resume and os.path.exists(rp):
        st = torch.load(rp, map_location=dev, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        losses, curve, start = st["losses"], st["curve"], st["step"] + 1
        rng = np.random.default_rng(a.seed + start)
        log(f"resumed from step {st['step']}")
    eval_at = [int(x) for x in a.eval_at.split(",") if x]
    for step in range(start, a.steps + 1):
        loss = m.loss(data.batch(a.batch, rng, dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step(); sched.step()
        losses.append(loss.item())
        if step % 50 == 0 or step == 1:
            log(f"step {step:6d}  loss {np.mean(losses[-50:]):.4f}  {time.time() - t0:.0f}s")
        if step in eval_at and a.eval_episodes:  # same episode seeds at every checkpoint and for every encoder
            curve[step] = evaluate(m, a.eval_episodes, 1000, run, a.query_every, a.flow_steps, log=log, tag=f"eval_rollouts_{step}")
            log(f"[step {step}] SUCCESS RATE {curve[step]['success_rate']:.1%}  mean max reward {curve[step]['mean_max_reward']:.2f}/4")
            m.train()
        if a.ckpt_every and (step % a.ckpt_every == 0 or step == a.steps):
            m.save_pretrained(os.path.join(run, f"ckpt_{step}"))
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            losses=losses, curve=curve), rp + ".tmp")
            os.replace(rp + ".tmp", rp)  # atomic: a crash while saving keeps the previous file
    res = dict(task=a.task, eval_curve={str(k): v for k, v in curve.items()}, head=cfg.head, encoder=cfg.encoder, pretrained=cfg.pretrained_encoder, readout=cfg.readout, seed=a.seed,
               steps=a.steps, batch=a.batch, device=dev, params=m.num_params(), train_seconds=round(time.time() - t0, 1),
               final_train_loss=float(np.mean(losses[-50:])))
    open(os.path.join(run, "metrics.csv"), "w").write("step,loss\n" + "".join(f"{i + 1},{l:.6f}\n" for i, l in enumerate(losses)))
    m.save_pretrained(os.path.join(run, "model"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k = max(1, len(losses) // 50)
        sm = [np.mean(losses[max(0, i - k):i + 1]) for i in range(len(losses))]
        plt.figure(figsize=(6, 3.5)); plt.plot(losses, alpha=.3); plt.plot(sm); plt.yscale("log")
        plt.xlabel("step"); plt.ylabel("train loss"); plt.title(f"ALOHA {cfg.head} · {cfg.encoder}"); plt.tight_layout()
        plt.savefig(os.path.join(run, "loss.png"), dpi=140); plt.close()
    except Exception as e:
        log(f"(loss.png skipped: {e})")
    if a.eval_episodes and not eval_at:
        res["eval"] = evaluate(m, a.eval_episodes, 1000, run, a.query_every, a.flow_steps, log=log)
        log(f"SUCCESS RATE {res['eval']['success_rate']:.1%}  mean max reward {res['eval']['mean_max_reward']:.2f}/4")
    open(os.path.join(run, "results.json"), "w").write(json.dumps(res, indent=2))
    log(f"all outputs in {run}")


def eval_cmd(a):
    dev = a.device or _device()
    m = VLAMPolicy.from_pretrained(a.ckpt).to(dev).eval()
    if os.path.isdir(a.ckpt):
        run = os.path.dirname(os.path.abspath(a.ckpt))
    else:  # Hugging Face repo id
        run = os.path.join(a.out, "eval-" + a.ckpt.replace("/", "--"))
    os.makedirs(run, exist_ok=True)
    log = print
    res = evaluate(m, a.episodes, a.seed, run, a.query_every, a.flow_steps, log=log)
    log(f"SUCCESS RATE {res['success_rate']:.1%}  mean max reward {res['mean_max_reward']:.2f}/4")
    open(os.path.join(run, f"eval_{a.episodes}ep.json"), "w").write(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "eval"])
    ap.add_argument("--task", default="transfer", choices=list(TASKS))
    ap.add_argument("--cvae-mask-pad", dest="cvae_mask_pad", action="store_true", help="mask padded steps in the CVAE encoder, as ACT does")
    ap.add_argument("--encoder", default="yolo11n.pt")
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--readout", default="pool", choices=["pool", "ssm"])
    ap.add_argument("--p3-pool", dest="p3_pool", default="", help="rows x columns kept from the finest YOLO map, e.g. 12x16 (default 8x8)")
    ap.add_argument("--seg-fuse", dest="seg_fuse", action="store_true", help="replace P3 with the fused map of the mask branch (yolo26n-seg.pt)")
    ap.add_argument("--head", default="act", choices=["act", "flow"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--dec-layers", dest="dec_layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--enc-lr-mult", dest="enc_lr_mult", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="runs/aloha")
    ap.add_argument("--eval-episodes", dest="eval_episodes", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--query-every", dest="query_every", type=int, default=1)
    ap.add_argument("--flow-steps", dest="flow_steps", type=int, default=4)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ckpt-every", dest="ckpt_every", type=int, default=0, help="save ckpt_<step>/ and resume.pt every N steps")
    ap.add_argument("--eval-at", dest="eval_at", default="", help="comma list of steps, e.g. 25000,50000,100000 (uses --eval-episodes)")
    ap.add_argument("--resume", default=None, help="existing run folder to continue from its resume.pt")
    args = ap.parse_args()
    set_task(args.task)
    {"prep": prep, "train": train, "eval": eval_cmd}[args.cmd](args)
