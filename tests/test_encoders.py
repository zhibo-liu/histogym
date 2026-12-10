"""编码器注册表（任务书 27-A）。

- 注册表每个名字字段齐全，`dim` 与实际输出一致（需要权重：本地缓存里没有就 skip，不下载）
- resnet50 走注册表的特征与 v0.3.0 缓存（旧路径提的）一致：随机 8 张前景 tile allclose
"""

import os

import numpy as np
import pytest
import torch

from histogym.data.encoders import ENCODER_INPUT, ENCODERS, load_encoder, weights_cached

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = "data/camelyon16-mini32"
SLIDE = "tumor_075"
H5 = os.path.expanduser(f"~/data/features/historl/resnet50-t256-o1/{SLIDE}.h5")


def test_registry_fields():
    assert set(ENCODERS) == {"resnet50", "gigapath-flash", "virchow2", "uni2-h",
                             "h-optimus-0", "phikon-v2", "midnight"}
    for name, spec in ENCODERS.items():
        assert {"dim", "input", "norm", "load", "fp16"} <= set(spec), name
        assert len(spec["norm"]) == 2 and len(spec["norm"][0]) == 3, name
        assert ENCODER_INPUT[name] == spec["input"]
    assert not ENCODERS["resnet50"]["fp16"]      # v0.2.5 口径：fp32


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_output_dim(name):
    if not weights_cached(name):
        pytest.skip(f"{name}: weights not in local cache")
    enc = load_encoder(name, DEVICE)
    S = enc.input_size
    rgb = torch.randint(0, 256, (3, S, S, 3), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(0))
    out = enc.encode(rgb)
    assert out.dtype == torch.float32
    assert tuple(out.shape) == (3, ENCODERS[name]["dim"])
    assert torch.isfinite(out).all()
    del enc
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


@pytest.mark.skipif(not (os.path.exists(H5) and os.path.exists(f"{ROOT}/{SLIDE}.tif")
                         and weights_cached("resnet50")),
                    reason="mini32 slide / resnet50 cache / weights missing")
def test_resnet50_matches_v030_cache():
    import h5py
    import openslide
    from openslide.deepzoom import DeepZoomGenerator
    with h5py.File(H5, "r") as f:
        z = int(f.attrs["z_last"])
        feats, idx = f[f"L{z}"][()], f[f"L{z}_index"][()]
        T, S = int(f.attrs["tile_size"]), int(f.attrs["input_size"])
    ys, xs = np.nonzero(idx >= 0)
    pick = np.random.default_rng(0).choice(len(ys), size=8, replace=False)
    dz = DeepZoomGenerator(openslide.OpenSlide(f"{ROOT}/{SLIDE}.tif"), tile_size=T,
                           overlap=1, limit_bounds=False)
    tiles = [np.asarray(dz.get_tile(z, (int(xs[i]), int(ys[i]))).convert("RGB").resize((S, S)),
                        dtype=np.uint8) for i in pick]
    enc = load_encoder("resnet50", DEVICE)
    out = enc.encode(torch.from_numpy(np.stack(tiles))).cpu().numpy().astype(np.float16)
    ref = feats[idx[ys[pick], xs[pick]]]
    np.testing.assert_allclose(out.astype(np.float32), ref.astype(np.float32),
                               rtol=1e-2, atol=1e-2)


# ---- 27-E：check_env × 每个编码器 × afterstate × L=5（mini32 的 tumor_075；缓存缺就 skip）----

@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_check_env_afterstate(name):
    from stable_baselines3.common.env_checker import check_env

    from histogym.envs.histo_env import HistoEnv
    img, xml = f"{ROOT}/{SLIDE}.tif", f"{ROOT}/{SLIDE}.xml"
    h5 = os.path.expanduser(f"~/data/features/historl/{name}-t256-o1/{SLIDE}.h5")
    if not (os.path.exists(img) and os.path.exists(xml) and os.path.exists(h5)):
        pytest.skip(f"{name}: slide or feature cache {h5} missing")
    e = HistoEnv(img_path=img, xml_path=xml, tile_size=256, result_path="/tmp/histo_enc_results",
                 levels=5, target_offset=1, obs_mode="feature",
                 feature_root="~/data/features/historl", encoder=name, obs_context="afterstate")
    D = ENCODERS[name]["dim"]
    assert e.observation_space["feature"].shape == (D,)
    assert int(np.prod(e.observation_space["context"].shape)) == 6 * D
    check_env(e, warn=True)
    e.close()
