#!/usr/bin/env bash
# 任务书 37-F：Fig. 4 高清 demo 图 + 每道题四段视频（CPU）。
#   bash scripts/paper_fig4.sh [report_dir=records/2026-10-14-paper-gaps]
# 选题（35-B 的 results/traj35 逐步轨迹，c16 val full，classifier-descent 与 DAgger-bfs seed 0 det
# **都成功**的窗口共 5 个：test_021 / 030 / 090 / 105 / 113）：主图 test_021（macro），备选 test_030（micro），
# 对照 test_064（三条都失败、PPO 停在根；35 的 lfull-best-* 视频已有）。
# 输出：
#   paper/figures/fig4-demo.png / .pdf            主图，3000 px 宽（10 in × 300 dpi）；paper/ 不进仓库
#   paper/figures/fig4-demo-<slide>.png           备选 / 对照，同规格
#   videos/fig4/                                  上面三张的拷贝（随 videos/ 一起 rsync）
#   <report_dir>/fig4-demo.png                    主图 2000 px 宽（同一版面降采样；附件体积限制）
#   <report_dir>/fig4/*.jpg                       备选 / 对照的 JPEG 预览
#   videos/lfull-fig4-<slide>-<policy>.mp4        bfs / cd / dagger / ppo，index.csv 追加行
set -euo pipefail
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
REP=${1:-records/2026-10-14-paper-gaps}
T=results/traj35
TRAJ="bfs=$T/bfs-lfull.jsonl cd=$T/classifier-descent-lfull.jsonl dagger=$T/dagger-lfull-det.jsonl ppo=$T/ppo-lfull-det.jsonl"
mkdir -p paper/figures videos/fig4 "$REP/fig4"

python scripts/render_demo_figure.py --slide test_021 --traj $TRAJ --width_in 10 --pdf \
  --out paper/figures/fig4-demo.png
python scripts/render_demo_figure.py --slide test_021 --traj $TRAJ --px 2000 \
  --out "$REP/fig4-demo.png"
for s in test_030 test_064; do
  python scripts/render_demo_figure.py --slide $s --traj $TRAJ --width_in 10 \
    --out paper/figures/fig4-demo-$s.png
  python scripts/render_demo_figure.py --slide $s --traj $TRAJ --px 2000 \
    --out videos/fig4/tmp-$s.png --jpg_copy "$REP/fig4"
  mv "$REP/fig4/tmp-$s.jpg" "$REP/fig4/fig4-demo-$s.jpg"; rm videos/fig4/tmp-$s.png
done
cp paper/figures/fig4-demo*.png paper/figures/fig4-demo.pdf videos/fig4/

python - "$REP" <<'PY'
import csv, json, os, subprocess, sys
sys.path.insert(0, "scripts")
from make_videos import describe, zip_of
from select_cases import stats
rep = sys.argv[1]
T = "results/traj35"
src = {"bfs": ("bfs-lfull", ["--policy", "bfs"], "bfs oracle"),
       "cd": ("classifier-descent-lfull", ["--policy", "classifier-descent"], "classifier-descent"),
       "dagger": ("dagger-lfull-det", ["--policy", zip_of("dagger-bfs-virchow2-lfull-s0")],
                  "DAgger-bfs seed 0 (det)"),
       "ppo": ("ppo-lfull-det", ["--policy", "model", "--model",
                                 zip_of("main-ppo-virchow2-lfull-s0")], "PPO seed 0 (det)")}
trajs = {k: {(t["slide"], t["rep"]): t for t in map(json.loads, open(f"{T}/{v[0]}.jsonl"))}
         for k, v in src.items()}
rows = []
for slide in ("test_021", "test_030"):
    for pol, (tag, extra, title) in src.items():
        t = trajs[pol][(slide, 0)]
        b = len(trajs["bfs"][(slide, 0)]["steps"])
        f = f"lfull-fig4-{slide}-{pol}.mp4"
        out = os.path.join("videos", f)
        if not os.path.exists(out):
            cmd = [sys.executable, "scripts/render_episode.py", "--config", "configs/ppo_lnull.yaml",
                   "--encoder", "virchow2", "--set", "feature_store_mode=mmap", "--split", "val",
                   "--window", f"{slide} {t['window']}", "--device", "cpu", "--side_panel",
                   "--thumb_level", "z_whole+2", "--max_frames", "64",
                   "--title", f"{title} · L=full · fig4", "--out", out] + extra
            if pol == "ppo":
                cmd += ["--actions", " ".join(str(s["action"]) for s in t["steps"])]
            r = subprocess.run(cmd, capture_output=True, text=True)
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("[render]")]
            print(f, line[0] if line else "ERROR " + r.stderr[-400:], flush=True)
        st = stats(t)
        rows.append({"file": f, "L": "full", "category": "fig4", "policy": pol, "slide": slide,
                     "window": t["window"], "label": t["label"],
                     "result": "success" if t["success"] else "fail", "steps": len(t["steps"]),
                     "bfs_steps": b, "tiles": st["tiles"], "k_max": st["k_max"],
                     "rule": "cd-and-dagger-success", "exists": int(os.path.exists(out)),
                     "what": describe(t, b),
                     "why": "论文 Fig. 4：classifier-descent 与 DAgger-bfs 都成功的整片题（37-F）",
                     "conclusion": "paper/figures/fig4-demo*.png 的同一道题"})
idx = os.path.join("videos", "index.csv")
old = list(csv.DictReader(open(idx)))
keep = [r for r in old if r["category"] != "fig4"]
with open(idx, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(old[0]))
    w.writeheader()
    w.writerows(keep + rows)
with open(os.path.join(rep, "fig4-cases.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(old[0]))
    w.writeheader()
    w.writerows(rows + [r for r in old if r["slide"] == "test_064" and r["L"] == "full"
                        and r["category"] == "best"])
print("index.csv:", len(keep), "+", len(rows))
PY
echo "[paper_fig4] done"
