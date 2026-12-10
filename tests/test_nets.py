"""28-F：SimBa 头的形状与 SB3 接入（不建环境，只用一个假 Dict 空间）。"""
import numpy as np
import torch
from gymnasium import spaces

from histogym.nets import SimBaExtractor


def test_simba_shape_and_residual():
    sp = spaces.Dict({"feature": spaces.Box(-np.inf, np.inf, (16,), np.float32),
                      "context": spaces.Box(-np.inf, np.inf, (96,), np.float32),
                      "pos": spaces.Box(0, 1, (3,), np.float32)})
    ext = SimBaExtractor(sp, hidden=32, n_blocks=2)
    assert ext.features_dim == 32
    obs = {k: torch.randn(5, *v.shape) for k, v in sp.spaces.items()}
    out = ext(obs)
    assert out.shape == (5, 32) and torch.isfinite(out).all()
    # 键的拼接顺序固定（排序），与 dict 插入顺序无关
    obs2 = {k: obs[k] for k in reversed(list(obs))}
    assert torch.equal(ext(obs2), out)
