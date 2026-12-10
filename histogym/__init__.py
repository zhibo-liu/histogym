from importlib.metadata import PackageNotFoundError, version as _dist_version

from gymnasium.envs.registration import register, registry

from histogym.envs.histo_env import HistoEnv

# 04 §7.3：import histogym 即注册 gymnasium id；重复 import / reload 不重复注册
if "HistoGym-v0" not in registry:
    register(id="HistoGym-v0", entry_point="histogym.envs.histo_env:HistoEnv")

# 版本号只写在 pyproject.toml 一处，这里从已安装的包里读；没有安装（直接从源码目录 import）时给占位值
try:
    __version__ = _dist_version("histogym")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["HistoEnv", "__version__"]
