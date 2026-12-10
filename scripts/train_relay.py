"""课程接力（任务书 32-E1，06 §15.3 F6 / F14）：L 3 → 5 → 7 → full 各 `segment_timesteps` 步，
段间只换 config（`levels`、窗口表、`max_step`），策略与优化器参数接上一段的 `_final.zip`
（`train_agent.py --init_from`）。

    python scripts/train_relay.py --name abl-E-relay-s0 --seed 0 --encoder virchow2 \\
        --segments 3:configs/ppo_l3.yaml,5:configs/ppo_l5.yaml,7:configs/ppo_l7.yaml,full:configs/ppo_lnull.yaml \\
        --segment_timesteps 125000

每段是一个普通的 run 目录：前几段名 `<name 去掉 -s<k>>seg-l<L>-s<k>`（例 `abl-E-relayseg-l3-s0`），
**最后一段的 run 名就是 `--name`**（benchmark.py 按它的 `.done` 判整条接力完成）。已有 `.done` 的段
跳过（续跑）；每段结束 train_agent 照常在自己的 L 上做 eval_final。
"""
import argparse
import glob
import os
import subprocess
import sys


def done_dir(name):
    for d in sorted(glob.glob(os.path.join("runs", f"*-{name}")), reverse=True):
        if os.path.basename(d)[16:] == name and os.path.exists(os.path.join(d, ".done")):
            return d
    return None


def segment_name(name, L, last):
    if last:
        return name
    stem, _, seed = name.rpartition("-s")
    return f"{stem}seg-l{L}-s{seed}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--segments", required=True, help="L:config,L:config,...（L = 数字或 full）")
    p.add_argument("--encoder", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--segment_timesteps", type=int, required=True)
    args = p.parse_args()

    segs = [s.split(":", 1) for s in args.segments.split(",")]
    prev_zip = None
    for i, (L, cfg) in enumerate(segs):
        name = segment_name(args.name, L, i == len(segs) - 1)
        d = done_dir(name)
        if d is None:
            cmd = [sys.executable, "scripts/train_agent.py", "--algo", "ppo", "--config", cfg,
                   "--encoder", args.encoder, "--seed", str(args.seed),
                   "--total_timesteps", str(args.segment_timesteps), "--name", name]
            if prev_zip:
                cmd += ["--init_from", prev_zip]
            print("[relay]", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
            d = done_dir(name)
            if d is None:
                raise SystemExit(f"[relay] {name}: 训练结束但没有 .done")
        else:
            print(f"[relay] {name}: 已完成（{d}），跳过", flush=True)
        zips = sorted(glob.glob(os.path.join(d, "checkpoint", "*_final.zip")))
        prev_zip = zips[-1]
    print("[relay] done", flush=True)


if __name__ == "__main__":
    main()
