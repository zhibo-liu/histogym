"""
按 cases.csv 批量出视频并写 videos/index.csv、videos/README.md（任务书 35-B 步骤 4–6）。

    python scripts/make_videos.py --cases results/traj35/cases.csv --traj_dir results/traj35 \\
        --out_dir videos --frames_dir records/<date>-visuals-probes/frames --jobs 4

每个 (L, 类别) 窗口 4 段：PPO（按 cases.csv 的动作序列重放，概率条来自同一个模型）、bfs、
dagger-bfs（seed 0，det）、classifier-descent；文件名 `l<L>-<类别>-<策略>.mp4`。另加两段专题：
  lfull-topic-entropy-ppo.mp4   gap-D-ent-lfull-s1（34-D 熵最高的 seed）det：下几层就停
  l7-topic-collapse-ppo.mp4     main-ppo-virchow2-l7-s2（熵归零的 seed）det：贴边不动
专题窗口的取法：该模型 det 轨迹里按「最深层深 k_max」取众数那一组（= 典型行为），组内取 bfs 步数
最长的窗口。
每段的「发生了什么」由轨迹统计自动生成（步数、下钻 / 横移 / 退回次数、最深层深、末尾是否在两格间
来回），不是人看视频写的；「像不像医生」之类的判断不在这里下。
已存在的 mp4 跳过（--force 重做）。渲染在 CPU 上、特征走 mmap。
"""

import argparse
import collections
import csv
import glob
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from select_cases import bfs_table, load_jsonl, positions, stats  # noqa: E402

A_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "ZOOM_IN", "ZOOM_OUT", "STAY"]
POLICY_LABEL = {"ppo": "PPO", "bfs": "bfs (oracle shortest path)", "dagger": "DAgger-bfs",
                "cd": "classifier-descent"}
CAT_WHY = {
    "best": "PPO 在这档用最短（或最接近最短）步数做对的窗口",
    "worst": "PPO 在这档的典型失败：死循环 / 贴边",
    "interesting": "PPO 走了弯路的窗口（退回—横移—再下钻，或步数远多于最短路）",
}


def cfg_of(L):
    return "configs/ppo_lnull.yaml" if L == "full" else f"configs/ppo_l{L}.yaml"


def zip_of(run):
    return sorted(glob.glob(f"runs/*-{run}/checkpoint/*_final.zip"))[0]


def describe(t, bfs):
    """轨迹 -> 一句话（中文）。"""
    st = stats(t)
    steps = t["steps"]
    pos = positions(t)
    z0 = int(pos[0][0])
    moved = [s for s in steps if s.get("moved", True)]
    n_in = sum(s["action"] == 4 for s in moved)
    n_out = sum(s["action"] == 5 for s in moved)
    n_lat = sum(s["action"] in (0, 1, 2, 3) for s in moved)
    n_noop = len(steps) - len(moved)
    n_on = sum(bool(s.get("on")) for s in steps)
    if t["success"]:
        s = f"{len(steps)} 步成功（bfs 最短 {bfs} 步）：下钻 {n_in} 次、横移 {n_lat} 次、退回 {n_out} 次"
        if st["n_corr"]:
            s += f"，其中 {st['n_corr']} 次是退回—横移—再下钻"
        if n_noop:
            s += f"，{n_noop} 步没动（贴边或 STAY）"
        return s + "。"
    s = (f"{len(steps)} 步未成功（bfs 最短 {bfs} 步）：最深到第 {st['k_max']} 层（k，从窗口根算），"
         f"共踩 {st['tiles']} 块 tile，下钻 {n_in} / 横移 {n_lat} / 退回 {n_out} / 没动 {n_noop}")
    # 末尾循环：从后往前数，位置集合保持 ≤ 2 个的最长后缀
    def suffix(n_states):
        seen, m = [], 0
        for p in reversed(pos):
            if p not in seen:
                if len(seen) == n_states:
                    break
                seen.append(p)
            m += 1
        return seen, m

    one, m1 = suffix(1)
    two, m2 = suffix(2)
    if m1 >= 7:
        s += f"；末 {m1 - 1} 步停在 k={int(one[0][0]) - z0} 的同一格"
    elif m2 >= 7:
        ks = sorted(int(p[0]) - z0 for p in two)
        s += f"；末 {m2 - 1} 步在 k={ks[0]} 与 k={ks[1]} 的两个位置之间来回"
    s += f"；{n_on}/{len(steps)} 步压着肿瘤"
    if st["k_on"] >= 0:
        s += f"（压着肿瘤时最深 k={st['k_on']}）"
    return s + "。"


def conclusion(L, cat, pol):
    if pol == "bfs":
        return "参照上界：同一窗口的最短路（09 §4 参照行；08「参照策略」）"
    if pol == "dagger":
        return "模仿 bfs 的策略在同一窗口上的表现（09 §4 IL 行；08「参照策略」）"
    if pol == "cd":
        return "有监督下钻（逐层分类器打分）在同一窗口上的表现（09 §4 参照行；08「参照策略」）"
    if cat == "topic-entropy":
        return "08「PPO 的行为」[2026-10-08] full 的 0 不是塌缩：熵撑住仍只下几层（06 §18.1）"
    if cat == "topic-collapse":
        return "08「PPO 的行为」[2026-10-08] 熵归零与 0 成功率在 L7 一一对应"
    if L == "full":
        return "09 §4 full 列 = 0；08「PPO 的行为」[2026-10-08] full 的 0 不是塌缩"
    if cat == "worst":
        return f"09 §5（算法 × 难度）；08「PPO 的行为」：L={L} 的失败形态"
    return f"09 §4 L={L} 列；09 §3 难度曲线"


def pick_topic(trajs, bfs, L):
    by_k = collections.defaultdict(list)
    for t in trajs:
        if not t["success"]:
            by_k[stats(t)["k_max"]].append(t)
    k = max(by_k, key=lambda q: (len(by_k[q]), -q))
    return sorted(by_k[k], key=lambda t: (-bfs.get((t["slide"], L, t["window"]), 0),
                                          t["slide"], t["window"]))[0], k, len(by_k[k]), len(trajs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default="results/traj35/cases.csv")
    p.add_argument("--traj_dir", default="results/traj35")
    p.add_argument("--eval_windows", default="splits/c16-eval-windows.csv")
    p.add_argument("--out_dir", default="videos")
    p.add_argument("--frames_dir", required=True)
    p.add_argument("--thumb_level", default="z_whole+2")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_render", action="store_true", help="只重写 index.csv / README.md")
    args = p.parse_args()

    bfs = bfs_table(args.eval_windows)
    cases = list(csv.DictReader(open(args.cases)))
    traj = {}

    def lookup(tag, slide, window, rep=0):
        if tag not in traj:
            traj[tag] = {(t["slide"], t["window"], t["rep"]): t
                         for t in load_jsonl(os.path.join(args.traj_dir, tag + ".jsonl"))}
        return traj[tag][(slide, window, rep)]

    jobs = []   # dict(file, L, category, policy, slide, window, label, traj, render args, rule)
    for c in cases:
        L, cat, slide, window = c["L"], c["category"], c["slide"], c["window"]
        b = bfs.get((slide, L, window), 0)
        src = {"ppo": (f"ppo-l{L}-{c['source']}", int(c["rep"])),
               "bfs": (f"bfs-l{L}", None), "dagger": (f"dagger-l{L}-det", 0),
               "cd": (f"classifier-descent-l{L}", None)}
        for pol in ("ppo", "bfs", "dagger", "cd"):
            tag, rep = src[pol]
            if rep is None:     # run_policy 的 rep = 该 slide 内的 episode 序号
                if tag not in traj:
                    traj[tag] = {}
                    for t in load_jsonl(os.path.join(args.traj_dir, tag + ".jsonl")):
                        traj[tag][(t["slide"], t["window"], 0)] = t
                t = traj[tag][(slide, window, 0)]
            else:
                t = lookup(tag, slide, window, rep)
            if pol == "ppo":
                extra = ["--policy", "model", "--model", zip_of(f"main-ppo-virchow2-l{L}-s0"),
                         "--actions", c["actions"]]
                title = f"PPO seed 0 ({c['source']}) · L={L} · {cat}"
            elif pol == "bfs":
                extra, title = ["--policy", "bfs"], f"bfs oracle · L={L} · {cat}"
            elif pol == "dagger":
                extra = ["--policy", zip_of(f"dagger-bfs-virchow2-l{L}-s0")]
                title = f"DAgger-bfs seed 0 (det) · L={L} · {cat}"
            else:
                extra, title = ["--policy", "classifier-descent"], f"classifier-descent · L={L} · {cat}"
            jobs.append({"file": f"l{L}-{cat}-{pol}.mp4", "L": L, "category": cat, "policy": pol,
                         "slide": slide, "window": window, "label": c["label"], "traj": t,
                         "bfs": b, "extra": extra, "title": title, "rule": c["rule"],
                         "why": CAT_WHY[cat] + ("" if c["rule"] == "strict"
                                                else f"（选取规则放宽：{c['rule']}）")})
    for L, tag, run, cat, fname, what in (
            ("full", "ppo-ent-s1-lfull-det", "gap-D-ent-lfull-s1", "topic-entropy",
             "lfull-topic-entropy-ppo.mp4", "ent_coef 0.01、熵没有归零的 seed"),
            ("7", "ppo-s2-l7-det", "main-ppo-virchow2-l7-s2", "topic-collapse",
             "l7-topic-collapse-ppo.mp4", "熵归零（塌缩）的 seed")):
        trajs = load_jsonl(os.path.join(args.traj_dir, tag + ".jsonl"))
        t, k, n, tot = pick_topic(trajs, bfs, L)
        jobs.append({"file": fname, "L": L, "category": cat, "policy": "ppo", "slide": t["slide"],
                     "window": t["window"], "label": t["label"], "traj": t,
                     "bfs": bfs.get((t["slide"], L, t["window"]), 0),
                     "extra": ["--policy", "model", "--model", zip_of(run), "--actions",
                               " ".join(str(s["action"]) for s in t["steps"])],
                     "title": f"PPO {run} (det) · L={L}", "rule": "topic",
                     "why": f"专题：{run}（{what}）det 的典型行为——{tot} 个窗口里 {n} 个最深只到 "
                            f"k={k}，取其中 bfs 步数最长的窗口"})

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.frames_dir, exist_ok=True)

    def render(j):
        out = os.path.join(args.out_dir, j["file"])
        png = os.path.join(args.frames_dir, os.path.splitext(j["file"])[0] + ".png")
        if os.path.exists(out) and os.path.exists(png) and not args.force:
            return j["file"], "skip"
        cmd = [sys.executable, "scripts/render_episode.py", "--config", cfg_of(j["L"]),
               "--encoder", "virchow2", "--set", "feature_store_mode=mmap", "--split", "val",
               "--window", f"{j['slide']} {j['window']}", "--device", "cpu", "--side_panel",
               "--thumb_level", args.thumb_level, "--max_frames", "64", "--title", j["title"],
               "--frames_png", png, "--out", out] + j["extra"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2")
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("[render]")]
        if r.returncode != 0 or not line:
            return j["file"], "ERROR " + r.stderr[-600:]
        m = re.search(r"steps=(\d+) success=(True|False)", line[0])
        want = (len(j["traj"]["steps"]), bool(j["traj"]["success"]))
        got = (int(m.group(1)), m.group(2) == "True")
        return j["file"], ("ok" if got == want else f"MISMATCH render {got} vs traj {want}")

    if not args.no_render:
        with ThreadPoolExecutor(args.jobs) as ex:
            for name, status in ex.map(render, jobs):
                print(f"[make_videos] {name}: {status}", flush=True)

    rows = []
    for j in jobs:
        t = j["traj"]
        st = stats(t)
        rows.append({"file": j["file"], "L": j["L"], "category": j["category"],
                     "policy": j["policy"], "slide": j["slide"], "window": j["window"],
                     "label": j["label"], "result": "success" if t["success"] else "fail",
                     "steps": len(t["steps"]), "bfs_steps": j["bfs"], "tiles": st["tiles"],
                     "k_max": st["k_max"], "rule": j["rule"],
                     "exists": int(os.path.exists(os.path.join(args.out_dir, j["file"]))),
                     "what": describe(t, j["bfs"]), "why": j["why"],
                     "conclusion": conclusion(j["L"], j["category"], j["policy"])})
    with open(os.path.join(args.out_dir, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(args.out_dir, "README.md"), "w") as f:
        f.write(
            "# videos/\n\n"
            "`scripts/render_episode.py` 的输出（一道题一段 mp4），**mp4 不进仓库**，只在 gpu-server 上；"
            "本文件与 `index.csv`（同内容，机器可读）进仓库。下载到 Mac："
            "`scp gpu-server:~/projects/historl/videos/*.mp4 .`。\n\n"
            "v0.3.9（任务书 35-B）的 50 段：c16 val 固定窗口、编码器 virchow2；每个 (L, 类别) 窗口四段——"
            "PPO（主表 seed 0）、bfs、dagger-bfs（seed 0）、classifier-descent（文件名里写 `cd`）——"
            "加两段专题。再生成：`bash scripts/export_trajectories.sh && python scripts/select_cases.py "
            "&& python scripts/make_videos.py --frames_dir <报告附件>/frames`。"
            "每段另有 `<名字>.frames.png`（起点 / 首次到达最深层 / 终点三帧原尺寸，同在 `videos/`）；"
            "报告附件 `frames/` 里是缩小的同一张。\n\n"
            "画面：左 = agent 此刻看到的 tile；中 = 六个动作落点的 tile 与策略概率（参照策略只标所选动作）；"
            "右 = 整张缩略图（绿线肿瘤、虚线框窗口、红框视野）与窗口放大图（蓝线 = 已走轨迹）；"
            "底栏 = step / action / reward / shaping / Φ / k / overlap。\n\n"
            "「发生了什么」一列由轨迹统计自动生成（`scripts/make_videos.py::describe`），k = 相对窗口根的层深。"
            "类别的选取规则见 `scripts/select_cases.py` 文件头；规则放宽过的在「为什么选它」里标明。\n\n"
            "v0.2.8（任务书 25）的 9 段旧视频（`l3-ppo-success.mp4`、`l5-greedy.mp4`、`lnull-ppo.mp4` 等，"
            "mini32 的模型）仍在同目录，未删未覆盖，命令见 `records/2026-09-28-diagnosis.md` §3。\n\n"
            "| 文件 | 窗口 | 发生了什么 | 为什么选它 | 对应结论 |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| `{r['file']}` | {r['slide']} · {r['window']} · {r['label']} | "
                    f"{r['what']} | {r['why']} | {r['conclusion']} |\n")
    missing = [r["file"] for r in rows if not r["exists"]]
    print(f"[make_videos] index {len(rows)} 行；缺 mp4：{missing or '无'}")


if __name__ == "__main__":
    main()
