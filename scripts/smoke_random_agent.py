"""随机 agent 跑 N 步，测环境每步耗时。

用法:
    python scripts/smoke_random_agent.py --steps 1000
"""
import argparse
import time
from collections import Counter

import numpy as np

from histogym.envs.histo_env import HistoEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--img_path", default="data/minicamelyon16/tumor_001.tif")
    p.add_argument("--xml_path", default="data/minicamelyon16/tumor_001.xml")
    p.add_argument("--tile_size", type=int, default=128)
    p.add_argument("--result_path", default="./results")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--max_step", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward_mode", choices=["sparse", "dense"], default="dense")
    return p.parse_args()


def main():
    args = parse_args()
    env = HistoEnv(args.img_path, args.xml_path, args.tile_size,
                   args.result_path, max_step=args.max_step, verbose=1,
                   reward_mode=args.reward_mode)
    env.action_space.seed(args.seed)

    t_reset0 = time.perf_counter()
    obs, info = env.reset(seed=args.seed)
    t_reset = time.perf_counter() - t_reset0
    print(f"reset: {t_reset * 1000:.1f} ms, obs image {obs['image'].shape} {obs['image'].dtype} pos {obs['pos']}, info {info}")

    per_step = []
    rewards = []
    overlaps = []
    actions = Counter()
    n_episodes = 0
    for i in range(args.steps):
        a = env.action_space.sample()
        actions[int(a)] += 1
        t0 = time.perf_counter()
        obs, r, terminated, truncated, info = env.step(a)
        per_step.append(time.perf_counter() - t0)
        rewards.append(r)
        overlaps.append(info["overlap"])
        assert obs["image"].shape == (3, args.tile_size, args.tile_size), obs["image"].shape
        if terminated or truncated:
            n_episodes += 1
            env.reset(seed=args.seed + n_episodes)

    per_step = np.asarray(per_step) * 1000  # ms
    rewards = np.asarray(rewards)
    overlaps = np.asarray(overlaps)
    print("\n================ smoke result ================")
    print(f"steps                 : {args.steps}")
    print(f"env step mean         : {per_step.mean():.2f} ms")
    print(f"env step median / p95 : {np.median(per_step):.2f} / "
          f"{np.percentile(per_step, 95):.2f} ms")
    print(f"env step min / max    : {per_step.min():.2f} / {per_step.max():.2f} ms")
    print(f"throughput            : {1000 / per_step.mean():.1f} steps/s")
    print(f"reward mean / sum     : {rewards.mean():.4f} / {rewards.sum():.2f}")
    print(f"overlap>0 steps       : {(overlaps > 0).sum()} / {args.steps}")
    print(f"action histogram      : {dict(sorted(actions.items()))}")
    print(f"final pos             : {env.agent_pos}")
    env.close()


if __name__ == "__main__":
    main()
