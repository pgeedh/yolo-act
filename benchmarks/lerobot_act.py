"""
LeRobot's own ACT with a choice of image encoder. Everything except the encoder follows the published model
lerobot/act_aloha_sim_transfer_cube_human: 480x640 images, 512-wide transformer, AdamW at 1e-5, batch 8, seed 1000, 100
actions executed before looking again. The default is 80,000 steps, the checkpoint LeRobot published (the learning rate is constant, so
stopping there equals their 80k checkpoint of a 100k run).

Runs in the separate environment .venv-ref, made by ./run.sh lerobot-setup:
  .venv-ref/bin/python benchmarks/lerobot_act.py prep
  .venv-ref/bin/python benchmarks/lerobot_act.py train --encoder yolo26n.pt
  .venv-ref/bin/python benchmarks/lerobot_act.py train --encoder resnet18        # their encoder, for a like-for-like control
  .venv-ref/bin/python benchmarks/benchmark.py --ckpt lerobot/act_aloha_sim_transfer_cube_human --episodes 50   # their weights

ResNet18 passes its last feature map (15x20, stride 32) to ACT. The YOLO encoder passes its stride-32 neck output, also 15x20.
As in LeRobot, BatchNorm is fully frozen. ImageNet normalisation is applied for ResNet18; YOLO gets the 0-1 images it was trained on.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aloha  # noqa: E402
from vlam import VLAMConfig, YOLOEncoder, _device  # noqa: E402

PUBLISHED = "lerobot/act_aloha_sim_transfer_cube_human"
HORIZON = 100


def use_full_resolution(task="transfer"):
    aloha.set_task(task)
    aloha.H, aloha.W = 480, 640
    aloha.CACHE = os.path.join(aloha.DATA, f"{task}_480x640")


class YOLOBackbone(nn.Module):
    """Pretrained YOLO backbone and neck; returns the stride-32 map in the form LeRobot's ACT expects."""

    def __init__(self, weights, pretrained):
        super().__init__()
        self.enc = YOLOEncoder(VLAMConfig(encoder=weights, pretrained_encoder=pretrained, image_hw=(480, 640)))
        self.channels = self.enc.channels[-1]
        for m in self.enc.modules():
            if isinstance(m, nn.BatchNorm2d):
                for p in m.parameters():
                    p.requires_grad_(False)

    def forward(self, x):
        return {"feature_map": self.enc(x)[-1]}

    def train(self, mode=True):
        super().train(mode)
        for m in self.enc.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self


class LeRobotACT(nn.Module):
    """LeRobot's ACTPolicy plus normalisation, with the predict() interface used by aloha.evaluate."""

    def __init__(self, encoder="yolo26n.pt", load_pretrained=True):
        super().__init__()
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        self.encoder, self.is_yolo = encoder, not encoder.startswith("resnet")
        cfg = ACTConfig(
            input_features={"observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
                            "observation.state": PolicyFeature(FeatureType.STATE, (14,))},
            output_features={"action": PolicyFeature(FeatureType.ACTION, (14,))},
            device="cpu", chunk_size=HORIZON, n_action_steps=HORIZON, vision_backbone="resnet18" if self.is_yolo else encoder,
            pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if load_pretrained and not self.is_yolo else None,
            dim_model=512, n_heads=8, dim_feedforward=3200, n_encoder_layers=4, n_decoder_layers=1, n_vae_encoder_layers=4,
            latent_dim=32, dropout=0.1, kl_weight=10.0, optimizer_lr=1e-5, optimizer_lr_backbone=1e-5, optimizer_weight_decay=1e-4)
        self.policy = ACTPolicy(cfg)
        if self.is_yolo:  # the only change to LeRobot's model
            act = self.policy.model
            act.backbone = YOLOBackbone(encoder, load_pretrained)
            act.encoder_img_feat_input_proj = nn.Conv2d(act.backbone.channels, cfg.dim_model, kernel_size=1)
        self.cfg = argparse.Namespace(horizon=HORIZON)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for n in ("s_mean", "a_mean"):
            self.register_buffer(n, torch.zeros(14))
        for n in ("s_std", "a_std"):
            self.register_buffer(n, torch.ones(14))

    @property
    def device(self):
        return self.s_mean.device

    def inputs(self, img, state):
        return {"observation.images.top": img if self.is_yolo else (img - self.img_mean) / self.img_std,
                "observation.state": (state - self.s_mean) / (self.s_std + 1e-8)}

    def loss(self, img, state, actions, pad):
        return self.policy({**self.inputs(img, state), "action": (actions - self.a_mean) / (self.a_std + 1e-8), "action_is_pad": pad})

    @torch.no_grad()
    def predict(self, images, text, state, steps=None):
        a = self.policy.predict_action_chunk(self.inputs(images[:, 0].to(self.device), state.to(self.device)))
        return a * self.a_std + self.a_mean

    def num_params(self):
        tot = sum(p.numel() for p in self.policy.parameters())
        enc = sum(p.numel() for p in self.policy.model.backbone.parameters())
        return dict(total=tot, encoder=enc, rest=tot - enc)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        json.dump(dict(policy="lerobot_act", encoder=self.encoder), open(os.path.join(path, "config.json"), "w"))
        torch.save(self.state_dict(), os.path.join(path, "pytorch_model.pt"))

    @classmethod
    def load(cls, path):
        if path == PUBLISHED:
            return cls.load_published()
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download
            path = snapshot_download(path, allow_patterns=["config.json", "pytorch_model.pt"])
        m = cls(json.load(open(os.path.join(path, "config.json")))["encoder"], load_pretrained=False)
        m.load_state_dict(torch.load(os.path.join(path, "pytorch_model.pt"), map_location="cpu"))
        return m

    @classmethod
    def load_published(cls):
        """LeRobot's trained weights and their own normalisation statistics."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        m = cls("resnet18", load_pretrained=False)
        m.policy.load_state_dict(load_file(hf_hub_download(PUBLISHED, "model.safetensors")), strict=True)
        pre = load_file(hf_hub_download(PUBLISHED, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
        for ours, theirs in (("s", "observation.state"), ("a", "action")):
            for k in ("mean", "std"):
                getattr(m, f"{ours}_{k}").copy_(pre[f"{theirs}.{k}"].flatten())
        return m


def is_lerobot_act(ckpt):
    if ckpt == PUBLISHED:
        return True
    f = os.path.join(ckpt, "config.json")
    if not os.path.isdir(ckpt):  # Hugging Face repo id
        from huggingface_hub import hf_hub_download
        f = hf_hub_download(ckpt, "config.json")
    return os.path.exists(f) and json.load(open(f)).get("policy") == "lerobot_act"


class Batches:
    """Shuffled passes over all frames, like LeRobot's dataloader. The order depends only on the seed, so resuming is exact."""

    def __init__(self, seed):
        self.d, self.seed = aloha.Aloha(HORIZON), seed

    def get(self, step, B, dev):
        d, per = self.d, self.d.n // B
        epoch, k = divmod(step - 1, per)
        if getattr(self, "epoch", None) != epoch:
            self.epoch, self.order = epoch, np.random.default_rng([self.seed, epoch]).permutation(d.n)
        i = self.order[k * B:(k + 1) * B]
        j = i[:, None] + np.arange(HORIZON)[None]
        end = d.last[i][:, None]
        img = torch.from_numpy(np.stack([d.frames[x] for x in i])).to(dev).permute(0, 3, 1, 2).contiguous().float().div_(255)
        t = lambda x: torch.from_numpy(x).to(dev)
        return img, t(d.states[i]), t(d.actions[np.minimum(j, end)]), t(j > end)


def train(a):
    dev = a.device or _device()
    torch.manual_seed(a.seed)
    data = Batches(a.seed)
    m = LeRobotACT(a.encoder)
    for k, x in (("s", data.d.states), ("a", data.d.actions)):
        getattr(m, k + "_mean").copy_(torch.from_numpy(x.mean(0))); getattr(m, k + "_std").copy_(torch.from_numpy(x.std(0)))
    m.to(dev)
    name = f"lerobot-act-{a.encoder.split('.')[0]}-{a.steps}st-s{a.seed}"
    run = os.path.join(a.out, name if a.task == "transfer" else f"{a.task}-{name}")
    os.makedirs(run, exist_ok=True)
    logf = open(os.path.join(run, "log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    opt = torch.optim.AdamW(m.policy.get_optim_params(), lr=1e-5, weight_decay=1e-4)
    losses, curve, start, spent = [], {}, 1, 0.0
    rp = os.path.join(run, "resume.pt")
    if os.path.exists(rp):
        st = torch.load(rp, map_location=dev, weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        losses, curve, start, spent = st["losses"], st["curve"], st["step"] + 1, st["spent"]
        log(f"resumed from step {start - 1}")
    json.dump(dict(vars(a), params=m.num_params()), open(os.path.join(run, "config.json"), "w"), indent=2)
    log(f"run folder: {run}\ndevice={dev} encoder={a.encoder} params={m.num_params()}")
    evals, params = [int(x) for x in a.eval_at.split(",") if x], [p for p in m.parameters() if p.requires_grad]
    m.train(); t0 = time.time()
    for step in range(start, a.steps + 1):
        loss, parts = m.loss(*data.get(step, a.batch, dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        losses.append((loss.item(), parts["l1_loss"]))
        if not np.isfinite(losses[-1][0]):
            raise SystemExit(f"loss is not finite at step {step}")
        if step % 100 == 0 or step == 1:
            l = np.mean(losses[-100:], 0)
            log(f"step {step:6d}  loss {l[0]:.4f}  l1 {l[1]:.4f}  {spent + time.time() - t0:.0f}s")
        ev = step in evals and a.eval_episodes
        if (a.ckpt_every and step % a.ckpt_every == 0) or ev or step == a.steps:
            spent += time.time() - t0
            m.save(os.path.join(run, f"ckpt_{step}"))
            if ev:
                curve[step] = aloha.evaluate(m, a.eval_episodes, 1000, run, query_every=HORIZON, log=log, tag=f"eval_rollouts_{step}")
                log(f"[step {step}] SUCCESS RATE {curve[step]['success_rate']:.1%}  mean max reward {curve[step]['mean_max_reward']:.2f}/4")
                m.train()
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), step=step, losses=losses, curve=curve, spent=spent), rp + ".tmp")
            os.replace(rp + ".tmp", rp)
            t0 = time.time()
    with open(os.path.join(run, "metrics.csv"), "w") as f:
        f.write("step,loss,l1\n" + "".join(f"{i + 1},{x:.6f},{y:.6f}\n" for i, (x, y) in enumerate(losses)))
    json.dump(dict(task=a.task, eval_curve={str(k): v for k, v in curve.items()}, head="lerobot-act", encoder=a.encoder, pretrained=True,
                   readout="stride-32 map", seed=a.seed, steps=a.steps, batch=a.batch, device=dev, params=m.num_params(),
                   train_seconds=round(spent, 1), final_train_loss=float(np.mean(losses[-100:], 0)[0])),
              open(os.path.join(run, "results.json"), "w"), indent=2)
    log(f"all outputs in {run}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train"])
    ap.add_argument("--task", default="transfer", choices=list(aloha.TASKS))
    ap.add_argument("--encoder", default="yolo26n.pt")
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--ckpt-every", dest="ckpt_every", type=int, default=5000)
    ap.add_argument("--eval-at", dest="eval_at", default="20000,40000,60000,80000")
    ap.add_argument("--eval-episodes", dest="eval_episodes", type=int, default=50)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="runs/aloha")
    args = ap.parse_args()
    use_full_resolution(args.task)
    aloha.prep(args) if args.cmd == "prep" else train(args)
