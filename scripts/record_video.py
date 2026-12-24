"""
Record chosen test episodes of a trained policy side by side, as a GIF and an MP4.

  python scripts/record_video.py --ckpt runs/aloha/<run>/model --seeds 1002,1004,1007 --out runs/video

Test episode k of the benchmark uses seed 1000 + k, so any benchmark episode can be replayed here.
For models trained with benchmarks/lerobot_act.py, run this with .venv-ref/bin/python.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))
import aloha  # noqa: E402
import lerobot_act  # noqa: E402


@torch.no_grad()
def episode(policy, seed, size, query_every):
    import cv2
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    env = gym.make(aloha.ENV, obs_type="pixels_agent_pos", max_episode_steps=aloha.MAX_STEPS)
    runner = aloha.ChunkRunner(policy, m=0.01, query_every=query_every)
    obs, _ = env.reset(seed=seed)
    frames, ok, done = [], False, False
    while not done:
        view = obs["pixels"]["top"]
        frames.append(cv2.resize(view, size, interpolation=cv2.INTER_AREA))
        img = cv2.resize(view, (aloha.W, aloha.H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img).permute(2, 0, 1).float().div_(255)[None, None].to(policy.device)
        s = torch.from_numpy(obs["agent_pos"]).float()[None].to(policy.device)
        obs, _, term, trunc, info = env.step(runner(x, [aloha.TASK], s).numpy())
        ok, done = ok or bool(info.get("is_success")), term or trunc
    frames.append(cv2.resize(obs["pixels"]["top"], size, interpolation=cv2.INTER_AREA))
    env.close()
    return frames, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="model folder or Hugging Face repo")
    ap.add_argument("--task", default="transfer", choices=list(aloha.TASKS))
    ap.add_argument("--seeds", default="1000,1001,1002")
    ap.add_argument("--out", default="runs/video", help="output path without extension")
    ap.add_argument("--width", type=int, default=320, help="width of each episode in pixels")
    a = ap.parse_args()
    aloha.set_task(a.task)
    if lerobot_act.is_lerobot_act(a.ckpt):
        lerobot_act.use_full_resolution(a.task)
        policy, every = lerobot_act.LeRobotACT.load(a.ckpt), lerobot_act.HORIZON
    else:
        policy, every = aloha.VLAMPolicy.from_pretrained(a.ckpt), 1
    policy = policy.to(aloha._device()).eval()
    eps = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        frames, ok = episode(policy, seed, (a.width, a.width * 3 // 4), every)
        print(f"seed {seed}: {'success' if ok else 'failure'}, {len(frames) - 1} steps", flush=True)
        eps.append(frames)
    n = max(map(len, eps)) + 50  # shorter episodes hold their last frame; everything holds for one more second
    video = np.stack([np.concatenate([e[min(i, len(e) - 1)] for e in eps], axis=1) for i in range(n)])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    h, w = video.shape[1:3]
    src = [aloha.ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "50", "-i", "-"]
    for ext, opts in (("mp4", ["-pix_fmt", "yuv420p", "-crf", "20"]),
                      ("gif", ["-vf", "fps=12.5,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none"])):
        subprocess.run([*src, *opts, f"{a.out}.{ext}"], input=video.tobytes(), check=True)
        print(f"{a.out}.{ext}: {os.path.getsize(f'{a.out}.{ext}') / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
