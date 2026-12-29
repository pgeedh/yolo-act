"""Cheap CPU checks: shapes, losses, save/load, padding mask, temporal ensembling. No downloads (random-init encoders)."""
import pathlib
import sys
import types

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import vlam  # noqa: E402


@pytest.mark.parametrize("head,encoder,readout", [("act", "yolo11n.pt", "pool"), ("flow", "yolo11n.pt", "ssm"),
                                                  ("act", "resnet18", "pool"), ("flow", "resnet18", "ssm")])
def test_selftest(head, encoder, readout):
    vlam.cmd_selftest(types.SimpleNamespace(encoder=encoder, pretrained=False, head=head, readout=readout))


def _small(head, encoder="yolo11n.pt", **kw):
    cfg = vlam.VLAMConfig(encoder=encoder, pretrained_encoder=False, head=head, horizon=4, state_dim=2,
                          action_dim=2, dec_layers=1, ctx_layers=1, image_hw=(64, 96), **kw)
    return vlam.VLAMPolicy(cfg)


def test_padding_mask_ignores_padded_steps():
    torch.manual_seed(0)
    m = _small("act", cvae_mask_pad=True).eval()
    b = dict(images=torch.rand(2, 1, 3, 64, 96), text=["a", "b"], state=torch.zeros(2, 2), actions=torch.zeros(2, 4, 2))
    pad = torch.tensor([[False, False, True, True]] * 2)
    torch.manual_seed(1); l0 = m.loss({**b, "pad": pad})
    b2 = {**b, "actions": b["actions"].clone()}
    b2["actions"][:, 2:] = 100.0  # padded steps get garbage targets
    torch.manual_seed(1); l1 = m.loss({**b2, "pad": pad})
    assert torch.allclose(l0, l1, atol=1e-5)


def test_chunk_runner_returns_one_action():
    m = _small("flow")
    r = vlam.ChunkRunner(m, steps=1)
    for _ in range(6):  # more steps than the horizon, so old chunks must be dropped
        a = r(torch.rand(1, 1, 3, 64, 96), ["go"], torch.zeros(1, 2))
        assert a.shape == (2,)
    assert len(r.chunks) <= 4


def test_finer_p3_grid_survives_save_and_load(tmp_path):
    m = _small("act", pool=((4, 6), 2, 1)).eval()
    x = (torch.rand(1, 1, 3, 64, 96), ["go"], torch.zeros(1, 2))
    assert m.vision(x[0]).shape[1] == 4 * 6 + 2 * 2 + 1
    m.save_pretrained(tmp_path)
    assert torch.allclose(m.predict(*x), vlam.VLAMPolicy.from_pretrained(str(tmp_path)).eval().predict(*x))


def test_seg_fuse_matches_ultralytics_and_survives_save_and_load(tmp_path):
    from ultralytics import YOLO
    m = _small("act", encoder="yolo26n-seg.yaml", seg_fuse=True).eval()
    x = torch.rand(1, 3, 64, 96)
    ref = YOLO("yolo26n-seg.yaml").model.eval()  # a full model given the same weights, read at Proto26.feat_fuse
    enc = m.vision.enc
    for a, b in zip(ref.model, enc.layers):
        a.load_state_dict(b.state_dict())
    ref.model[-1].proto.feat_refine.load_state_dict(enc.refine.state_dict())
    ref.model[-1].proto.feat_fuse.load_state_dict(enc.fuse.state_dict())
    seen = []
    ref.model[-1].proto.feat_fuse.register_forward_hook(lambda mod, i, o: seen.append(o))
    with torch.no_grad():
        ref(x)
        assert torch.allclose(seen[0], enc(x)[0], atol=1e-5)
    s = (x[None], ["go"], torch.zeros(1, 2))
    m.save_pretrained(tmp_path)
    assert torch.allclose(m.predict(*s), vlam.VLAMPolicy.from_pretrained(str(tmp_path)).eval().predict(*s))


def test_seg_fuse_rejects_detection_weights():
    with pytest.raises(ValueError):
        _small("act", seg_fuse=True)
