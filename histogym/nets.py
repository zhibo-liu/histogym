"""策略网络的可选特征提取器（任务书 28-F，06 §15.3 F9）。

`SimBaExtractor`：SimBa 式头（Lee et al. 2024 的简化版）。Dict 观测的各键先 flatten 再拼接，
然后 LayerNorm → Linear(hidden) → n_blocks × 残差块（LayerNorm → Linear → ReLU → Linear，
宽度都是 hidden）→ LayerNorm。其后接 `net_arch` 的 MLP。
只用于 28 的存档对照，主表不用。
"""
import torch
from torch import nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class _ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU(),
                                 nn.Linear(dim, dim))

    def forward(self, x):
        return x + self.net(x)


class SimBaExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict, hidden: int = 512, n_blocks: int = 2):
        self._keys = sorted(observation_space.spaces.keys())
        n_in = sum(int(torch.tensor(observation_space.spaces[k].shape).prod())
                   for k in self._keys)
        super().__init__(observation_space, features_dim=hidden)
        self.net = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, hidden),
                                 *[_ResBlock(hidden) for _ in range(n_blocks)],
                                 nn.LayerNorm(hidden))

    def forward(self, obs):
        x = torch.cat([obs[k].flatten(start_dim=1).float() for k in self._keys], dim=1)
        return self.net(x)


EXTRACTORS = {"simba": SimBaExtractor}
