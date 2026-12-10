"""任务书 47-C：图 5 候选的挑选（(c) 格规则）、渲染、轨迹拷贝、总览图。

    python scripts/examples47.py select-c  --out <report_dir>        # 按规则挑 (c) 格候选 -> select-c.csv
    python scripts/examples47.py render    --out <report_dir>        # 渲染全部候选，写 examples.csv
    python scripts/examples47.py sheet     --out <report_dir>        # examples-sheet.png

(c) 规则（任务书 47 §2 步骤 C）：family = ppo-tuned，L = 7，det；该局失败，且同 family ≥ 2 个 seed 的 det 都失败；
同窗口 classifier descent 成功；bfs 最短路含 ≥ 1 次横移；PPO 这一局到过目标层，并且在目标层的某一步，存在一个横移
落点 tile 与肿瘤重叠（overlap > 0）而该局从未走到那个位置。按那块的肿瘤占比（落点 tile 与肿瘤的面积比）从高到低取前 3。
同一窗口有多个失败 seed 时，取占比最高的那一局。
"""
import argparse
import json
import os
import subprocess
import sys

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EPS = "results/traj45/episodes.csv.gz"
INV = "records/2026-11-28-learned-strategies/inventory.csv"
VID = "videos/examples47"
RES = "results/examples47"
LAT = (0, 1, 2, 3)

# (panel, id, slide, L, window | None, run, mode, rep | None)；window None -> 由 slide + run + mode + rep 在 episodes 里唯一确定
FIXED = [
    ("a", "a1", "test_094", 6, "11 2 2", "tuned-A-l6-s0", "sto", 3),
    ("a", "a2", "test_038", 6, "12 2 7", "tuned-A-l6-s2", "sto", 7),
    ("a", "a3", "test_051", 6, "12 4 7", "tuned-A-l6-s2", "sto", 2),
    ("b", "b1", "test_074", 5, "13 9 17", "tuned-A-l5-s0", "det", 0),
    ("b", "b2", "test_102", 6, "12 5 4", "tuned-A-l6-s0", "sto", 1),
    ("b", "b3", "test_069", 6, "12 6 2", "tuned-A-l6-s0", "det", 0),
]
C_REF = ("c", "c0", "test_113", 7, "10 1 2", "paper-B2-lr1e-4-n2048-e0-s0", "det", 0)


def traj_index(family, run, mode):
    f = f"results/traj45/{family}/{run}-{mode}.jsonl"
    out = {}
    for line in open(f):
        r = json.loads(line)
        out[(r["slide"], r["window"], int(r["rep"]))] = r
    return out


def select_c(a):
    from render_episode import build_env
    d = pd.read_csv(EPS)
    inv = pd.read_csv(INV)
    x = d[(d.family == "ppo-tuned") & (d.L == 7) & (d["mode"] == "det")]
    g = x.groupby(["slide", "window"]).agg(nfail=("success", lambda s: int((s == 0).sum())),
                                           cd=("cd_success", "first"), bl=("bfs_lateral", "first")).reset_index()
    pool = g[(g.nfail >= 2) & (g.cd == 1) & (g.bl >= 1)]
    run0 = inv[(inv.family == "ppo-tuned") & (inv.L == 7)].iloc[0]
    cfg = yaml.safe_load(open(run0["config"]))
    cfg["feature_store_mode"] = "mmap"
    env = build_env(cfg, "val")
    tj = {r: traj_index("ppo-tuned", r, "det") for r in inv[(inv.family == "ppo-tuned") & (inv.L == 7)]["run"]}
    rows = []
    for w in pool.itertuples():
        win = tuple(int(v) for v in w.window.split())
        env.reset(seed=0, options={"slide": w.slide, "window": win})
        zt = env.z_target
        best = None
        for run, idx in tj.items():
            rec = idx.get((w.slide, w.window, 0))
            if rec is None or rec["success"]:
                continue
            pos = [list(map(float, rec["start"]))] + [[s["z"], s["x"], s["y"]] for s in rec["steps"]]
            visited = {tuple(p) for p in pos}
            reached = any(int(p[0]) == zt for p in pos)
            m = 0.0
            for p in pos[:-1]:
                if int(p[0]) != zt:
                    continue
                for act in LAT:
                    q = env.transition(p, act)
                    if tuple(q) == tuple(p) or tuple(q) in visited:
                        continue
                    env._overlap_at(q)
                    if env.if_overlap:
                        m = max(m, float(env.overlap_ratio))
            if reached and m > 0 and (best is None or m > best[0]):
                best = (m, run, len(rec["steps"]))
        if best:
            rows.append({"slide": w.slide, "window": w.window, "run": best[1], "tumor_frac": best[0], "ppo_steps": best[2],
                         "n_fail_seeds": w.nfail, "bfs_lateral": w.bl})
    df = pd.DataFrame(rows).sort_values("tumor_frac", ascending=False)
    df["selected"] = 0
    df.iloc[:3, df.columns.get_loc("selected")] = 1
    df.to_csv(os.path.join(a.out, "select-c.csv"), index=False, float_format="%.4f")
    print(f"pool {len(pool)}, 满足落点规则 {len(df)}")
    print(df.to_string())


def cands(a):
    """-> list of dict（panel, id, slide, L, window, run, mode, rep, family, seed）"""
    inv = pd.read_csv(INV)
    sc = pd.read_csv(os.path.join(a.out, "select-c.csv"))
    rows = list(FIXED)
    for i, r in enumerate(sc[sc.selected == 1].itertuples()):
        rows.append(("c", f"c{i + 1}", r.slide, 7, r.window, r.run, "det", 0))
    rows.append(C_REF)
    out = []
    for panel, cid, slide, L, win, run, mode, rep in rows:
        i = inv[inv.run == run].iloc[0]
        out.append(dict(panel=panel, id=cid, slide=slide, L=L, window=win, run=run, mode=mode, rep=rep,
                        family=i["family"], seed=int(i["seed"]), config=i["config"], checkpoint=i["checkpoint"]))
    return out


def render_cmd(c, kind, base, actions=None):
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    cmd = [sys.executable, "scripts/render_episode.py", "--config", c["config"], "--split", "val",
           "--window", f"{c['slide']} {c['window']}", "--side_panel", "--thumb_level", "z_whole+2", "--device", "cpu",
           "--set", "feature_store_mode=mmap", "--frames_png", base + ".png", "--out", base + ".mp4"]
    if kind == "ppo":
        cmd += ["--policy", "model", "--model", c["checkpoint"], "--actions", actions,
                "--title", f"{c['family']} s{c['seed']} L{c['L']}"]
    elif kind == "descent":
        cmd += ["--policy", "classifier-descent", "--title", f"classifier descent L{c['L']}"]
    else:
        cmd += ["--policy", "bfs", "--title", f"bfs L{c['L']}"]
    return cmd, env


def ref_rec(kind, L, slide, window):
    f = f"results/traj45/ref/{'classifier-descent' if kind == 'descent' else 'bfs'}-l{L}.jsonl"
    for line in open(f):
        r = json.loads(line)
        if r["slide"] == slide and r["window"] == window:
            return r
    return None


def render(a):
    d = pd.read_csv(EPS)
    rows = []
    for c in cands(a):
        e = d[(d.run == c["run"]) & (d.slide == c["slide"]) & (d.window == c["window"]) & (d["mode"] == c["mode"])
              & (d.rep == c["rep"])].iloc[0]
        kinds = ["ppo"] + (["descent", "bfs"] if c["panel"] in ("b", "c") else [])
        res = {}
        for kind in kinds:
            sub = os.path.join(VID, c["panel"])
            os.makedirs(sub, exist_ok=True)
            base = os.path.join(sub, f"{c['id']}-{kind}-L{c['L']}-{c['slide']}")
            cmd, env = render_cmd(c, kind, base, str(e["actions"]))
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            st = "ok" if p.returncode == 0 else "FAIL " + p.stderr[-300:]
            print(c["id"], kind, st[:200], flush=True)
            res[kind] = (base, st, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "")
            # 轨迹拷贝
            os.makedirs(RES, exist_ok=True)
            if kind == "ppo":
                rec = traj_index(c["family"], c["run"], c["mode"]).get((c["slide"], c["window"], int(c["rep"])))
            else:
                rec = ref_rec(kind, c["L"], c["slide"], c["window"])
            if rec is not None:
                with open(os.path.join(RES, f"{c['id']}-{kind}-L{c['L']}-{c['slide']}.jsonl"), "w") as f:
                    f.write(json.dumps(rec) + "\n")
        dd = ref_rec("descent", c["L"], c["slide"], c["window"]) if "descent" in kinds else None
        bb = ref_rec("bfs", c["L"], c["slide"], c["window"]) if "bfs" in kinds else None
        rows.append({"panel": c["panel"], "id": c["id"], "family": c["family"], "run": c["run"], "seed": c["seed"],
                     "L": c["L"], "slide": c["slide"], "window": c["window"], "label": e["label"], "mode": c["mode"],
                     "rep": c["rep"], "steps": int(e["steps"]), "bfs_steps": int(e["bfs_steps"]),
                     "success": int(e["success"]), "descent_success": int(e["cd_success"]),
                     "descent_steps": len(dd["steps"]) if dd else "", "bfs_rendered_steps": len(bb["steps"]) if bb else "",
                     "ppo_render": res["ppo"][1][:4], "descent_render": res.get("descent", ("", "", ""))[1][:4],
                     "bfs_render": res.get("bfs", ("", "", ""))[1][:4],
                     "ppo_file": res["ppo"][0] + ".mp4", "descent_file": res["descent"][0] + ".mp4" if "descent" in res else "",
                     "bfs_file": res["bfs"][0] + ".mp4" if "bfs" in res else ""})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "examples.csv"), index=False)
    print(pd.DataFrame(rows).to_string())


def sheet(a):
    """每条候选（PPO 那一局）一行：起点 / 关键转折 / 终点三帧横排；缩到 < 190 KB。"""
    from PIL import Image, ImageDraw
    ex = pd.read_csv(os.path.join(a.out, "examples.csv"))
    rows = []
    for r in ex.itertuples():
        png = r.ppo_file.replace(".mp4", ".frames.png")
        if not os.path.exists(png):
            continue
        im = Image.open(png).convert("RGB")
        h = im.height // 3
        strip = Image.new("RGB", (im.width * 3, h + 24), "white")
        for j in range(3):
            strip.paste(im.crop((0, j * h, im.width, (j + 1) * h)), (j * im.width, 24))
        ImageDraw.Draw(strip).text((4, 6), f"{r.id}  L{r.L} {r.slide} {r.window} {r.label}  {r.mode}"
                                   f"{'' if r.mode == 'det' else ' rep' + str(r.rep)}  PPO success={r.success}  "
                                   f"descent success={r.descent_success}  steps {r.steps} vs bfs {r.bfs_steps}", fill="black")
        rows.append(strip)
    g = Image.new("RGB", (rows[0].width, sum(x.height for x in rows)), "white")
    y = 0
    for x in rows:
        g.paste(x, (0, y))
        y += x.height
    out = os.path.join(a.out, "examples-sheet.png")
    for w, cl in ((1500, 16), (1300, 12), (1100, 10), (900, 8)):
        s = g.resize((w, round(g.height * w / g.width)), Image.LANCZOS)
        s.quantize(colors=cl, method=Image.MEDIANCUT, dither=Image.NONE).save(out, optimize=True)
        if os.path.getsize(out) < 190 * 1024:
            break
    print(out, os.path.getsize(out) // 1024, "KB", s.size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select-c", "render", "sheet"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"select-c": select_c, "render": render, "sheet": sheet}[a.cmd](a)
