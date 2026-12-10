"""
录制黄金轨迹。两个入口（docs/04-env-diagnosis.md §2.4）：

    python scripts/record_golden.py --what kinematics
        固定 seed 随机游走 200 步，存 (action, pos, obs_sha256)，
        产出 tests/golden/v0.1.1-trajectory.json。**这份文件永远不改**，
        目标文件已存在时拒绝覆盖（除非 --force）。

    python scripts/record_golden.py --what reward --version 0.2.0
        读 v0.1.1-trajectory.json 的 action 序列重放（不重新采样），
        存每步 (reward, overlap, terminated)，
        产出 tests/golden/reward-v<version>.json。改 reward 的版本重录一份。

    python scripts/record_golden.py --what reward --version 0.2.6 --reward_mode dense
        同上，env 用 reward_mode=dense，另存每步 (shaping, phi)，
        产出 tests/golden/reward-v<version>-dense.json。
        v0.2.6：gamma_shaping=1.0、Phi 的 on(s)/d_z 改 tile box 口径，dense 黄金
        重录一次（任务书 20-C；sparse 黄金 reward-v0.2.2.json 不动）。
"""

import argparse
import hashlib
import json
import os

import numpy as np

from histogym.envs.histo_env import HistoEnv

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
TILE_SIZE = 128
RESULT_PATH = "/tmp/histo_golden_results"
GOLDEN_DIR = "tests/golden"
KINEMATICS_NAME = "v0.1.1-trajectory.json"
N_STEPS = 200
MAX_STEP = 2000
# seed=0 的随机游走 200 步内到不了最深 dz level（18），check_overlap 一次都不会被调用，
# 覆盖不到 issue #2 要改的代码。搜索后 seed=4 能在 200 步内命中最深层 41 次。
SEED = 4


def _make_env(reward_mode="sparse"):
    # 显式传会被后续版本改默认值的参数（04 §2.4）
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=TILE_SIZE,
                    result_path=RESULT_PATH, max_step=MAX_STEP,
                    success_reward=10.0, step_penalty=0.05, tau=0.25,
                    reward_mode=reward_mode, shaping_weight=5.0, shaping_dist_cap=16,
                    gamma_shaping=1.0,
                    # v0.2.7：窗口默认值也显式写死（06 §11 第 1 条）
                    levels=None, target_offset=0, obs_size=None)


def _obs_sha256(obs):
    return hashlib.sha256(np.ascontiguousarray(obs).tobytes()).hexdigest()


def record_kinematics(force):
    out_path = os.path.join(GOLDEN_DIR, KINEMATICS_NAME)
    if os.path.exists(out_path) and not force:
        raise SystemExit(f"{out_path} 已存在且永远不改；确实要重录请加 --force")

    env = _make_env()
    env.action_space.seed(SEED)
    obs, info = env.reset(seed=SEED)

    traj = [{"step": 0, "pos": [float(x) for x in info["pos"]], "reward": None,
             "obs_sha256": _obs_sha256(obs["image"])}]
    for i in range(N_STEPS):
        a = int(env.action_space.sample())
        obs, r, term, trunc, info = env.step(a)
        traj.append({
            "step": i + 1,
            "action": a,
            "pos": [float(x) for x in info["pos"]],
            "reward": float(r),
            "overlap": float(info["overlap"]),
            "obs_sha256": _obs_sha256(obs["image"]),
        })
    env.close()

    os.makedirs(GOLDEN_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"seed": SEED, "tile_size": TILE_SIZE, "n_steps": N_STEPS,
                   "trajectory": traj}, f, indent=2)
    print(f"wrote {len(traj)} steps to {out_path}")


def record_reward(version, reward_mode="sparse"):
    src_path = os.path.join(GOLDEN_DIR, KINEMATICS_NAME)
    suffix = "-dense" if reward_mode == "dense" else ""
    out_path = os.path.join(GOLDEN_DIR, f"reward-v{version}{suffix}.json")
    with open(src_path) as f:
        kin = json.load(f)
    actions = [s["action"] for s in kin["trajectory"][1:]]

    env = _make_env(reward_mode)
    env.reset(seed=kin["seed"])
    steps = []
    done = False
    for i, a in enumerate(actions):
        if done:
            # v0.2.2 起轨迹可能中途 terminated：之后的步记 null，测试跳过
            steps.append({"step": i + 1, "reward": None, "overlap": None, "terminated": None})
            continue
        obs, r, term, trunc, info = env.step(a)
        row = {"step": i + 1, "reward": float(r),
               "overlap": float(info["overlap"]), "terminated": bool(term)}
        if reward_mode == "dense":
            row.update(shaping=float(info["shaping"]), phi=float(info["phi"]))
        steps.append(row)
        done = bool(term)
    env.close()

    with open(out_path, "w") as f:
        json.dump({"seed": kin["seed"], "tile_size": kin["tile_size"],
                   "n_steps": len(steps), "source": KINEMATICS_NAME,
                   "reward_mode": reward_mode,
                   "steps": steps}, f, indent=2)
    print(f"wrote {len(steps)} steps to {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--what", choices=["kinematics", "reward"], required=True)
    p.add_argument("--version", help="reward 黄金的版本号，如 0.2.0（--what reward 必填）")
    p.add_argument("--reward_mode", choices=["sparse", "dense"], default="sparse")
    p.add_argument("--force", action="store_true", help="允许覆盖运动学黄金（不应该用）")
    args = p.parse_args()
    if args.what == "kinematics":
        record_kinematics(args.force)
    else:
        if not args.version:
            p.error("--what reward 需要 --version")
        record_reward(args.version, args.reward_mode)


if __name__ == "__main__":
    main()
