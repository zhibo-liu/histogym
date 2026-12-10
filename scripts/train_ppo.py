"""PPO 基线训练（从 legacy/train_ppo.py 迁移）。

v0.3.2（任务书 29 步骤 3）起是 `scripts/train_agent.py --algo ppo` 的薄壳：env 构建、
callback、`_final.zip` 保存逻辑都在 train_agent.py，PPO 的行为与 v0.3.1 相同；旧命令照旧可用。

用法:
    CUDA_VISIBLE_DEVICES=0 python scripts/train_ppo.py --config configs/ppo_smoke.yaml
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_agent import main  # noqa: E402

if __name__ == "__main__":
    if "--algo" in sys.argv:
        sys.exit("train_ppo.py 固定 --algo ppo；其他算法用 scripts/train_agent.py")
    main(default_algo="ppo")
