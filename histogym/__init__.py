from gymnasium.envs.registration import register, registry

from histogym.envs.histo_env import HistoEnv

# 04 §7.3：import histogym 即注册 gymnasium id；重复 import / reload 不重复注册
if "HistoGym-v0" not in registry:
    register(id="HistoGym-v0", entry_point="histogym.envs.histo_env:HistoEnv")

__all__ = ["HistoEnv"]
