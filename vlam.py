"""
vlam.py - a single-file Vision-Language-Action policy built on a YOLO (Ultralytics) vision encoder.

    cameras --> YOLO backbone+neck (P3/P4/P5, pooled to a few tokens) --+
    text    --> hashed-word embedding ----------------------------------+--> context transformer
    state   --> MLP -------------------------------------------------------+        |
                                                                                    v
                          noise/action chunk --> DiT decoder (adaLN time, cross-attn to context)
                                                 head="flow": flow matching, 1-10 Euler steps
                                                 head="act" : one-shot regression (ACT-style, 1 pass)

Dependencies: torch, ultralytics (for the YOLO encoder). Nothing else.

    python vlam.py selftest            # shapes, loss, backward, save/load
    python vlam.py demo --head flow    # trains on a built-in toy task and evaluates it
    python vlam.py bench               # latency of predict()

    from vlam import VLAMPolicy, VLAMConfig
    policy = VLAMPolicy(VLAMConfig(action_dim=7, state_dim=7, horizon=16))
    loss = policy.loss(dict(images=imgs, text=["pick up the cup"], state=s, actions=a))
    actions = policy.predict(imgs, ["pick up the cup"], s, steps=4)

License: AGPL-3.0, the license of ultralytics, which this file imports.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- config
@dataclass
class VLAMConfig:
    # encoder
    encoder: str = "yolo11n.pt"      # "resnet18" | any ultralytics detection checkpoint (.pt) or .yaml (random init)
    pretrained_encoder: bool = True  # False -> build from yaml skeleton, no download
    freeze_encoder: bool = False
    freeze_bn: bool = True           # keep BatchNorm statistics fixed (good for small batches)
    pool: tuple = (8, 4, 2)          # grid per scale (P3, P4, P5): p means p x p, (rows, columns) also works; 84 tokens
    seg_fuse: bool = False           # YOLO26 segmentation weights only: replace P3 with the map the mask branch fuses from P3, P4 and P5
    num_cams: int = 1
    image_size: int = 224            # square size, multiple of 32
    image_hw: tuple | None = None    # (H, W), both multiples of 32; overrides image_size for non-square cameras
    # policy
    dim: int = 256
    heads: int = 8
    ctx_layers: int = 2
    dec_layers: int = 4
    state_dim: int = 2
    action_dim: int = 2
    horizon: int = 8                 # action chunk length
    head: str = "flow"               # "flow" | "act" (act = CVAE + one-shot decoder, as in Zhao et al. 2023)
    readout: str = "pool"            # "pool" (adaptive-pooled tokens) | "ssm" (spatial-softmax keypoints)
    keypoints: int = 32              # keypoints per scale for readout="ssm"
    latent_dim: int = 32             # CVAE style variable z (head="act")
    kl_weight: float = 10.0          # ACT default
    cvae_mask_pad: bool = False      # ACT masks padded steps inside the CVAE encoder; False = what the reported runs used
    # text
    vocab: int = 4096
    max_words: int = 16
    dropout: float = 0.0

    def to_json(self):
        return json.dumps(asdict(self))


# ----------------------------------------------------------------------------- YOLO encoder
class YOLOEncoder(nn.Module):
    """Runs an Ultralytics detection model up to its Detect head and returns the neck feature maps."""

    def __init__(self, cfg: VLAMConfig):
        super().__init__()
        from ultralytics import YOLO  # lazy import

        weights = cfg.encoder
        if not cfg.pretrained_encoder and weights.endswith(".pt"):
            weights = weights[:-3] + ".yaml"
        det = YOLO(weights).model
        self.layers = nn.ModuleList(list(det.model)[:-1])
        self.save = set(det.save)
        self.out_idx = list(det.model[-1].f)  # e.g. [16, 19, 22] for yolo11
        self.refine = self.fuse = None
        if cfg.seg_fuse:  # the two Proto26 layers that run before mask prototypes are made
            proto = getattr(det.model[-1], "proto", None)
            if not hasattr(proto, "feat_fuse"):
                raise ValueError(f"seg_fuse needs YOLO26 segmentation weights such as yolo26n-seg.pt, not {cfg.encoder}")
            self.refine, self.fuse = proto.feat_refine, proto.feat_fuse
        self.freeze_bn = cfg.freeze_bn and cfg.pretrained_encoder  # frozen BN needs real running stats
        for p in self.parameters():
            p.requires_grad_(not cfg.freeze_encoder)
        with torch.no_grad():
            h, w = cfg.image_hw or (cfg.image_size, cfg.image_size)
            feats = self.features(torch.zeros(1, 3, h, w))
        self.channels = [f.shape[1] for f in feats]

    def features(self, x):
        y = []
        for m in self.layers:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        feats = [y[i] for i in self.out_idx]
        if self.fuse is not None:  # same steps as Proto26.forward in ultralytics, up to feat_fuse
            p3 = feats[0]
            for i, conv in enumerate(self.refine):
                p3 = p3 + F.interpolate(conv(feats[i + 1]), scale_factor=2 ** (i + 1), mode="nearest")
            feats[0] = self.fuse(p3)
        return feats

    def forward(self, x):
        return self.features(x)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self


class ResNetEncoder(nn.Module):
    """torchvision ResNet18 exposing layer2/3/4 maps (strides 8/16/32): the standard ACT / Diffusion Policy encoder."""

    def __init__(self, cfg: VLAMConfig):
        super().__init__()
        import torchvision

        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if cfg.pretrained_encoder else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.l2, self.l3, self.l4 = r.layer2, r.layer3, r.layer4
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.freeze_bn = cfg.freeze_bn and cfg.pretrained_encoder  # frozen BN needs real running stats
        for p in self.parameters():
            p.requires_grad_(not cfg.freeze_encoder)
        self.channels = [128, 256, 512]

    def forward(self, x):
        x = self.stem((x - self.mean) / self.std)
        f2 = self.l2(x); f3 = self.l3(f2); f4 = self.l4(f3)
        return [f2, f3, f4]

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self


def build_encoder(cfg: VLAMConfig):
    return ResNetEncoder(cfg) if cfg.encoder.lower().startswith("resnet") else YOLOEncoder(cfg)


def grid(p):
    return (p, p) if isinstance(p, int) else tuple(p)


def pool_to(x, p):
    """Adaptive average pool to p×p, or to p = (rows, columns). MPS only supports divisible sizes, so resize to a multiple first."""
    ph, pw = grid(p)
    h, w = x.shape[-2:]
    if h % ph or w % pw:
        x = F.interpolate(x, size=(math.ceil(h / ph) * ph, math.ceil(w / pw) * pw), mode="bilinear", align_corners=False)
    return F.adaptive_avg_pool2d(x, (ph, pw))


class VisionTokens(nn.Module):
    """images [B,N,3,H,W] in [0,1] -> tokens [B, N*T, dim]."""

    def __init__(self, cfg: VLAMConfig):
        super().__init__()
        self.enc = build_encoder(cfg)
        self.pool = cfg.pool
        self.num_cams = cfg.num_cams
        self.ssm = cfg.readout == "ssm"
        if self.ssm:  # spatial softmax: K keypoint maps per scale -> expected (x, y) -> one token per scale
            self.proj = nn.ModuleList([nn.Conv2d(c, cfg.keypoints, 1) for c in self.enc.channels])
            self.kp = nn.ModuleList([nn.Linear(2 * cfg.keypoints, cfg.dim) for _ in self.enc.channels])
            t = len(self.enc.channels)
        else:
            self.proj = nn.ModuleList([nn.Conv2d(c, cfg.dim, 1) for c in self.enc.channels])
            t = sum(math.prod(grid(p)) for p in cfg.pool)
        self.pos = nn.Parameter(torch.randn(1, 1, t, cfg.dim) * 0.02)
        self.cam = nn.Parameter(torch.randn(1, cfg.num_cams, 1, cfg.dim) * 0.02)
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, images):
        B, N = images.shape[:2]
        feats = self.enc(images.flatten(0, 1))
        toks = []
        for i, f in enumerate(feats):
            if self.ssm:
                h = self.proj[i](f)                                   # [B*N,K,h,w]
                K, hh, ww = h.shape[1:]
                a = h.flatten(2).softmax(-1)                          # [B*N,K,hh*ww]
                gy = torch.linspace(-1, 1, hh, device=f.device).repeat_interleave(ww)
                gx = torch.linspace(-1, 1, ww, device=f.device).repeat(hh)
                kp = torch.cat([(a * gx).sum(-1), (a * gy).sum(-1)], -1)  # [B*N,2K]
                toks.append(self.kp[i](kp).unsqueeze(1))              # [B*N,1,dim]
            else:
                g = pool_to(self.proj[i](f), self.pool[i])            # [B*N,dim,p,p]
                toks.append(g.flatten(2).transpose(1, 2))             # [B*N,p*p,dim]
        x = torch.cat(toks, 1).view(B, N, -1, toks[0].shape[-1])
        x = x + self.pos + self.cam[:, :N]
        return self.norm(x.flatten(1, 2))


# ----------------------------------------------------------------------------- text
def tokenize(texts, vocab, max_words, device):
    ids = torch.zeros(len(texts), max_words, dtype=torch.long)  # 0 = pad
    for i, t in enumerate(texts):
        for j, w in enumerate(t.lower().split()[:max_words]):
            ids[i, j] = 1 + zlib.crc32(w.encode()) % (vocab - 1)
    return ids.to(device)


# ----------------------------------------------------------------------------- decoder
def sincos_time(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000 * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class DiTBlock(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        ln = lambda: nn.LayerNorm(d, elementwise_affine=False)
        self.n1, self.n2, self.n3 = ln(), ln(), ln()
        self.sa = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 9 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, ctx, c, ctx_pad):
        s1, c1, g1, s2, c2, g2, s3, c3, g3 = self.ada(c).unsqueeze(1).chunk(9, -1)
        h = self.n1(x) * (1 + c1) + s1
        x = x + g1 * self.sa(h, h, h, need_weights=False)[0]
        h = self.n2(x) * (1 + c2) + s2
        x = x + g2 * self.ca(h, ctx, ctx, key_padding_mask=ctx_pad, need_weights=False)[0]
        h = self.n3(x) * (1 + c3) + s3
        return x + g3 * self.mlp(h)


# ----------------------------------------------------------------------------- policy
class VLAMPolicy(nn.Module):
    def __init__(self, cfg: VLAMConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or VLAMConfig()
        hw = cfg.image_hw or (cfg.image_size, cfg.image_size)
        assert cfg.head in ("flow", "act") and all(v % 32 == 0 for v in hw)
        d = cfg.dim
        self.vision = VisionTokens(cfg)
        self.word = nn.Embedding(cfg.vocab, d, padding_idx=0)
        self.word_pos = nn.Parameter(torch.randn(1, cfg.max_words, d) * 0.02)
        self.state_in = nn.Sequential(nn.Linear(cfg.state_dim, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, cfg.heads, 4 * d, cfg.dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.ctx_enc = nn.TransformerEncoder(layer, cfg.ctx_layers, enable_nested_tensor=False)
        self.act_in = nn.Linear(cfg.action_dim, d)
        self.act_pos = nn.Parameter(torch.randn(1, cfg.horizon, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([DiTBlock(d, cfg.heads, cfg.dropout) for _ in range(cfg.dec_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.action_dim)
        if cfg.head == "act":  # CVAE: (state, action chunk) -> z. Used in training only; z=0 at test time.
            self.cvae_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.cvae_state = nn.Linear(cfg.state_dim, d)
            self.cvae_act = nn.Linear(cfg.action_dim, d)
            self.cvae_pos = nn.Parameter(torch.randn(1, cfg.horizon + 2, d) * 0.02)
            cl = nn.TransformerEncoderLayer(d, cfg.heads, 4 * d, cfg.dropout, batch_first=True,
                                            norm_first=True, activation="gelu")
            self.cvae_enc = nn.TransformerEncoder(cl, 2, enable_nested_tensor=False)
            self.cvae_out = nn.Linear(d, 2 * cfg.latent_dim)
            self.z_in = nn.Linear(cfg.latent_dim, d)
        for n in ("a_mean", "s_mean"):
            self.register_buffer(n, torch.zeros(cfg.action_dim if n[0] == "a" else cfg.state_dim))
        for n in ("a_std", "s_std"):
            self.register_buffer(n, torch.ones(cfg.action_dim if n[0] == "a" else cfg.state_dim))

    # -- utilities
    @property
    def device(self):
        return next(self.parameters()).device

    def set_stats(self, actions, states):
        """actions [..,A], states [..,S]: dataset tensors used for normalisation."""
        a, s = actions.reshape(-1, actions.shape[-1]), states.reshape(-1, states.shape[-1])
        self.a_mean.copy_(a.mean(0)); self.a_std.copy_(a.std(0).clamp_min(1e-6))
        self.s_mean.copy_(s.mean(0)); self.s_std.copy_(s.std(0).clamp_min(1e-6))

    def num_params(self):
        tot = sum(p.numel() for p in self.parameters())
        enc = sum(p.numel() for p in self.vision.enc.parameters())
        return dict(total=tot, encoder=enc, rest=tot - enc)

    # -- core
    def cvae_encode(self, a, state, pad=None):
        """a: normalised action chunk [B,H,A]. Returns (mu, logvar) of the style variable z."""
        B = a.shape[0]
        s = self.cvae_state((state - self.s_mean) / self.s_std).unsqueeze(1)
        x = torch.cat([self.cvae_cls.expand(B, -1, -1), s, self.cvae_act(a)], 1) + self.cvae_pos
        kpm = None
        if pad is not None and self.cfg.cvae_mask_pad:
            kpm = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=a.device), pad.to(a.device)], 1)
        mu, logvar = self.cvae_out(self.cvae_enc(x, src_key_padding_mask=kpm)[:, 0]).chunk(2, -1)
        return mu, logvar.clamp(-10, 10)

    def encode_context(self, images, text, state, z=None):
        dev = self.device
        v = self.vision(images)
        ids = tokenize(text, self.cfg.vocab, self.cfg.max_words, dev)
        w = self.word(ids) + self.word_pos
        s = self.state_in((state - self.s_mean) / self.s_std).unsqueeze(1)
        parts = [v, w, s]
        pads = [torch.zeros(v.shape[:2], dtype=torch.bool, device=dev), ids == 0,
                torch.zeros(s.shape[:2], dtype=torch.bool, device=dev)]
        if z is not None:  # style token, like ACT
            parts.append(self.z_in(z).unsqueeze(1))
            pads.append(torch.zeros(z.shape[0], 1, dtype=torch.bool, device=dev))
        pad = torch.cat(pads, 1)
        return self.ctx_enc(torch.cat(parts, 1), src_key_padding_mask=pad), pad

    def denoise(self, x, t, ctx, pad):
        c = self.t_mlp(sincos_time(t, self.cfg.dim))
        h = self.act_in(x) + self.act_pos
        for b in self.blocks:
            h = b(h, ctx, c, pad)
        return self.out(self.out_norm(h))

    def loss(self, batch):
        """batch: images [B,N,3,H,W] float in [0,1], text list[str], state [B,S], actions [B,H,A]."""
        dev = self.device
        images, state, act = batch["images"].to(dev), batch["state"].to(dev), batch["actions"].to(dev)
        a = (act - self.a_mean) / self.a_std
        pad = batch.get("pad")  # optional [B,H] bool, True where the chunk runs past the episode end
        keep = None if pad is None else (~pad.to(dev)).float()[..., None]
        reduce = (lambda x: x.mean()) if keep is None else (lambda x: (x * keep).sum() / (keep.sum() * x.shape[-1]).clamp_min(1))
        B = a.shape[0]
        if self.cfg.head == "act":
            mu, logvar = self.cvae_encode(a, state, pad)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            ctx, pad = self.encode_context(images, batch["text"], state, z)
            pred = self.denoise(torch.zeros_like(a), torch.zeros(B, device=dev), ctx, pad)
            kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
            return reduce((pred - a).abs()) + self.cfg.kl_weight * kl
        ctx, pad = self.encode_context(images, batch["text"], state)
        t = torch.rand(B, device=dev)
        eps = torch.randn_like(a)
        x_t = (1 - t[:, None, None]) * eps + t[:, None, None] * a
        pred = self.denoise(x_t, t, ctx, pad)
        return reduce((pred - (a - eps)) ** 2)

    @torch.no_grad()
    def predict(self, images, text, state, steps: int = 4):
        """Returns de-normalised action chunk [B,H,A]. `steps` only matters for head='flow'."""
        was = self.training
        self.eval()
        dev = self.device
        images, state = images.to(dev), state.to(dev)
        B = images.shape[0]
        z = torch.zeros(B, self.cfg.latent_dim, device=dev) if self.cfg.head == "act" else None
        ctx, pad = self.encode_context(images, text, state, z)
        shape = (B, self.cfg.horizon, self.cfg.action_dim)
        if self.cfg.head == "act":
            x = self.denoise(torch.zeros(shape, device=dev), torch.zeros(B, device=dev), ctx, pad)
        else:
            x = torch.randn(shape, device=dev)
            for k in range(steps):
                t = torch.full((B,), k / steps, device=dev)
                x = x + self.denoise(x, t, ctx, pad) / steps
        self.train(was)
        return x * self.a_std + self.a_mean

    # -- persistence (HF-friendly: config.json + pytorch_model.pt)
    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w") as f:
            f.write(self.cfg.to_json())
        torch.save(self.state_dict(), os.path.join(path, "pytorch_model.pt"))

    @classmethod
    def from_pretrained(cls, path, map_location="cpu", subfolder=None):
        if not os.path.isdir(path):  # treat as a Hugging Face repo id
            from huggingface_hub import snapshot_download
            path = snapshot_download(path, allow_patterns=[f"{subfolder}/*"] if subfolder else ["config.json", "pytorch_model.pt"])
        if subfolder:  # e.g. "checkpoints/step_25000"
            path = os.path.join(path, subfolder)
        d = json.load(open(os.path.join(path, "config.json")))
        d["pool"] = tuple(d["pool"])
        d["image_hw"] = tuple(d["image_hw"]) if d.get("image_hw") else None
        d["pretrained_encoder"] = False  # weights come from the checkpoint, skip the YOLO download
        m = cls(VLAMConfig(**d))
        m.load_state_dict(torch.load(os.path.join(path, "pytorch_model.pt"), map_location=map_location))
        return m


# ----------------------------------------------------------------------------- closed-loop runner
class ChunkRunner:
    """Closed-loop wrapper (batch size 1). Queries the policy every `query_every` env steps and
    temporally ensembles the overlapping chunks like ACT: w_i = exp(-m * i), i = 0 is the oldest chunk.
    Usage: runner.reset(); action = runner(images, [text], state) once per env step."""

    def __init__(self, policy, m: float = 0.01, query_every: int = 1, steps: int = 4):
        self.policy, self.m, self.query_every, self.steps = policy, m, query_every, steps
        self.reset()

    def reset(self):
        self.t, self.chunks = 0, []

    def __call__(self, images, text, state):
        H = self.policy.cfg.horizon
        if self.t % self.query_every == 0:
            self.chunks.append((self.t, self.policy.predict(images, text, state, steps=self.steps)[0].cpu()))
        self.chunks = [(s, c) for s, c in self.chunks if s + H > self.t]
        acts = torch.stack([c[self.t - s] for s, c in self.chunks])
        w = torch.exp(-self.m * torch.arange(len(acts)))
        self.t += 1
        return (acts * w[:, None]).sum(0) / w.sum()


# ----------------------------------------------------------------------------- toy task (no data needed)
class ReachToy:
    """Red and blue squares at random places; instruction 'reach red|blue'.
    Action chunk = straight path from the current position to the named square. Needs localisation + language."""

    def __init__(self, size=224, horizon=8, device="cpu"):
        self.size, self.H, self.device = size, horizon, device
        lin = torch.linspace(0, 1, size, device=device)
        self.yy, self.xx = torch.meshgrid(lin, lin, indexing="ij")

    def sample(self, B):
        d = self.device
        red, blue, s = (torch.rand(B, 2, device=d) * 0.8 + 0.1 for _ in range(3))
        img = torch.rand(B, 3, self.size, self.size, device=d) * 0.05
        half = 0.07
        for c, p in ((0, red), (2, blue)):
            m = ((self.xx[None] - p[:, 0, None, None]).abs() < half) & ((self.yy[None] - p[:, 1, None, None]).abs() < half)
            img[:, c] = torch.where(m, torch.ones_like(img[:, c]), img[:, c])
        pick = torch.rand(B, device=d) < 0.5
        target = torch.where(pick[:, None], red, blue)
        text = ["reach red" if r else "reach blue" for r in pick.tolist()]
        k = torch.linspace(1 / self.H, 1, self.H, device=d)[None, :, None]
        actions = s[:, None] + (target[:, None] - s[:, None]) * k
        return dict(images=img[:, None], text=text, state=s, actions=actions)


def _device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------- CLI
def cmd_selftest(a):
    cfg = VLAMConfig(encoder=a.encoder, pretrained_encoder=a.pretrained, readout=a.readout, state_dim=7, action_dim=7,
                     horizon=16, num_cams=2, head=a.head)
    m = VLAMPolicy(cfg)
    print("params:", m.num_params(), "| encoder channels:", m.vision.enc.channels)
    batch = dict(images=torch.rand(2, 2, 3, 224, 224), text=["pick up the cup", "open drawer"],
                 state=torch.randn(2, 7), actions=torch.randn(2, 16, 7))
    loss = m.loss(batch)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in m.vision.proj.parameters())
    out = m.predict(batch["images"], batch["text"], batch["state"], steps=4)
    assert out.shape == (2, 16, 7)
    m.save_pretrained("/tmp/vlam_selftest")
    m2 = VLAMPolicy.from_pretrained("/tmp/vlam_selftest").eval()
    m.eval()
    c1, _ = m.encode_context(batch["images"], batch["text"], batch["state"])
    c2, _ = m2.encode_context(batch["images"], batch["text"], batch["state"])
    assert torch.allclose(c1, c2, atol=1e-4)
    print(f"selftest OK  loss={loss.item():.4f}  out={tuple(out.shape)}  save/load round-trip OK")


def _frame(img, path, target, chunk, text, t, scale=2):
    """One video frame. img [3,H,W] float; path = positions so far; target and chunk in [0,1] image coordinates."""
    from PIL import Image, ImageDraw
    S = img.shape[-1]
    im = Image.fromarray((img.permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()).resize((S * scale, S * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    px = lambda p: (float(p[0]) * S * scale, float(p[1]) * S * scale)
    if chunk is not None:
        d.line([px(p) for p in chunk], fill=(255, 220, 0), width=2)      # yellow: predicted chunk
    if len(path) > 1:
        d.line([px(p) for p in path], fill=(0, 255, 120), width=2)       # green: executed path
    x, y = px(path[-1]); d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(0, 255, 120))
    x, y = px(target); d.ellipse([x - 12, y - 12, x + 12, y + 12], outline=(255, 255, 255), width=2)
    err = float((path[-1] - target).norm())
    d.text((6, 6), f"'{text}'  step {t}  error {err:.3f}", fill=(255, 255, 255))
    return im


def _write_video(frames, base, fps=6):
    """mp4 via OpenCV when available, plus a gif via Pillow. Returns the written paths."""
    out = []
    frames[0].save(base + ".gif", save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    out.append(base + ".gif")
    try:
        import cv2
        import numpy as np
        w, h = frames[0].size
        vw = cv2.VideoWriter(base + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(np.array(f), cv2.COLOR_RGB2BGR))
        vw.release()
        out.append(base + ".mp4")
    except ImportError:
        pass
    return out


def cmd_demo(a):
    dev = a.device or _device()
    torch.manual_seed(0)
    cfg = VLAMConfig(encoder=a.encoder, pretrained_encoder=a.pretrained, readout=a.readout, head=a.head, horizon=8,
                     state_dim=2, action_dim=2, dec_layers=3)
    m = VLAMPolicy(cfg).to(dev)
    env = ReachToy(cfg.image_size, cfg.horizon, dev)
    enc = [p for p in m.vision.enc.parameters()]
    rest = [p for n, p in m.named_parameters() if not n.startswith("vision.enc.")]
    opt = torch.optim.AdamW([dict(params=enc, lr=a.lr * 0.3), dict(params=rest, lr=a.lr)], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr * 0.3, a.lr], total_steps=a.steps, pct_start=0.1)
    # every run gets its own folder: config, log, metrics, results, loss curve, checkpoint, rollout videos
    stamp = time.strftime("%Y%m%d-%H%M%S")
    init = "pretrained" if cfg.pretrained_encoder else "random"
    run = os.path.join(a.out, f"{cfg.head}-{os.path.basename(cfg.encoder).split('.')[0]}-{cfg.readout}-{init}-{a.steps}st-{stamp}")
    os.makedirs(run, exist_ok=True)
    open(os.path.join(run, "config.json"), "w").write(json.dumps(dict(model=asdict(cfg), train=vars(a)), indent=2, default=str))
    logf = open(os.path.join(run, "log.txt"), "w")

    def log(s):
        print(s); logf.write(s + "\n"); logf.flush()

    log(f"run folder: {run}")
    log(f"device={dev} head={cfg.head} params={m.num_params()}")
    m.train()
    t0 = time.time()
    losses = []
    for step in range(1, a.steps + 1):
        loss = m.loss(env.sample(a.batch))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        losses.append(loss.item())
        if step % 50 == 0 or step == 1:
            log(f"step {step:5d}  loss {loss.item():.4f}  {time.time() - t0:.0f}s")
    # eval: error of the final waypoint (units: fraction of image width) vs. a 'do nothing' baseline
    torch.manual_seed(1)
    b = env.sample(256)
    res = dict(head=cfg.head, encoder=cfg.encoder, init=init, readout=cfg.readout, device=dev, steps=a.steps,
               batch=a.batch, params=m.num_params(), train_seconds=round(time.time() - t0, 1),
               final_train_loss=sum(losses[-20:]) / len(losses[-20:]), open_loop={})
    for steps in ([1, 2, 4, 10] if cfg.head == "flow" else [1]):
        pred = m.predict(b["images"], b["text"], b["state"], steps=steps)
        err = (pred[:, -1] - b["actions"][:, -1].to(dev)).norm(dim=-1)
        res["open_loop"][str(steps)] = dict(error=float(err.mean()), success=float((err < 0.05).float().mean()))
        log(f"eval steps={steps:2d}  final-waypoint error mean {err.mean():.3f}  success(<0.05) {(err < 0.05).float().mean():.1%}")
    stay = (b["state"].to(dev) - b["actions"][:, -1].to(dev)).norm(dim=-1)
    res["stay_put_error"] = float(stay.mean())
    log(f"baseline 'stay put' error {stay.mean():.3f}")
    # closed loop with temporal ensembling: the executed action becomes the next state
    runner, errs, paths, chunks = ChunkRunner(m, m=0.01, steps=4), [], [], []
    for i in range(32):
        runner.reset()
        s = b["state"][i:i + 1].to(dev)
        p, ck = [s[0].cpu()], []
        for _ in range(16):
            s = runner(b["images"][i:i + 1], b["text"][i:i + 1], s).to(dev)[None]
            ck.append(runner.chunks[-1][1]); p.append(s[0].cpu())
        paths.append(p); chunks.append(ck)
        errs.append((s[0] - b["actions"][i, -1].to(dev)).norm().item())
    errs = torch.tensor(errs)
    res["closed_loop"] = dict(error=float(errs.mean()), success=float((errs < 0.05).float().mean()), episodes=32, steps=16)
    log(f"closed loop (16 steps, temporal ensembling): final error {errs.mean():.3f}  success(<0.05) {(errs < 0.05).float().mean():.1%}")
    # ---- artifacts
    open(os.path.join(run, "metrics.csv"), "w").write("step,loss\n" + "".join(f"{i + 1},{l:.6f}\n" for i, l in enumerate(losses)))
    open(os.path.join(run, "results.json"), "w").write(json.dumps(res, indent=2))
    m.save_pretrained(os.path.join(run, "model"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k = max(1, len(losses) // 50)
        sm = [sum(losses[max(0, i - k):i + 1]) / len(losses[max(0, i - k):i + 1]) for i in range(len(losses))]
        plt.figure(figsize=(6, 3.5)); plt.plot(losses, alpha=.3); plt.plot(sm)
        plt.yscale("log"); plt.xlabel("step"); plt.ylabel("train loss"); plt.title(f"{cfg.head} · {cfg.encoder} · {init}")
        plt.tight_layout(); plt.savefig(os.path.join(run, "loss.png"), dpi=140); plt.close()
    except Exception as e:
        log(f"(loss.png skipped: {e})")
    try:
        frames = []
        for i in range(6):
            tgt = b["actions"][i, -1].cpu()
            for t in range(16):
                frames.append(_frame(b["images"][i, 0], paths[i][:t + 1], tgt, chunks[i][t], b["text"][i], t))
            last = _frame(b["images"][i, 0], paths[i], tgt, None, b["text"][i], 16)
            frames += [last] * 5
        log("videos: " + ", ".join(_write_video(frames, os.path.join(run, "rollouts"))))
    except Exception as e:
        log(f"(videos skipped: {e})")
    if a.save:
        m.save_pretrained(a.save); log(f"saved -> {a.save}")
    log(f"all outputs in {run}")


def cmd_bench(a):
    dev = a.device or _device()
    cfg = VLAMConfig(encoder=a.encoder, pretrained_encoder=a.pretrained, readout=a.readout, head=a.head, state_dim=7, action_dim=7, horizon=16)
    m = VLAMPolicy(cfg).to(dev).eval()
    x, s = torch.rand(1, 1, 3, 224, 224), torch.zeros(1, 7)
    sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: torch.mps.synchronize()) if dev == "mps" else (lambda: None)
    for steps in ([1, 4, 10] if cfg.head == "flow" else [1]):
        for _ in range(5):
            m.predict(x, ["pick up the cup"], s, steps=steps)
        sync(); t0 = time.time()
        for _ in range(30):
            m.predict(x, ["pick up the cup"], s, steps=steps)
        sync(); ms = (time.time() - t0) / 30 * 1000
        print(f"{dev} head={cfg.head} steps={steps}: {ms:.1f} ms/chunk  ({1000 / ms:.0f} chunks/s)  params={m.num_params()['total'] / 1e6:.1f}M")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "demo", "bench"])
    ap.add_argument("--encoder", default="yolo11n.pt")
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--head", default="flow", choices=["flow", "act"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save", default=None)
    ap.add_argument("--out", default="runs/toy", help="root folder; each demo run gets its own subfolder")
    ap.add_argument("--readout", default="pool", choices=["pool", "ssm"])
    args = ap.parse_args()
    {"selftest": cmd_selftest, "demo": cmd_demo, "bench": cmd_bench}[args.cmd](args)
