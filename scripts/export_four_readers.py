"""任务书 42：「同一张片，四种看法」——导出医生与各方法在三张切片上看过的全部 tile。

只读已有记录（逐步轨迹 jsonl、eval-final.csv、PathoGaze 样本表），不跑策略、不重放模型：

    python scripts/export_four_readers.py geometry   # 步骤 A：缩略图 + geometry.json
    python scripts/export_four_readers.py tiles      # 步骤 B：viewed-tiles.csv + episodes.csv
    python scripts/export_four_readers.py budget     # 步骤 D：budget-curves.csv
    python scripts/export_four_readers.py all

口径（与环境一致，不另写一套几何）：
  - 脚踩 tile = 每步 (z, floor x, floor y)；起点算第 0 步；
  - PPO / DAgger（obs_context = afterstate）：每个位置再加六个动作落点（`env.transition`），
    撞墙的落点与当前 tile 相同，自然不增加；
  - coarse level + descent：窗口根下 z_e = z_target − k 层全部前景 tile（`window_level_tiles`）+
    每次下钻前的四个子格（`children`）；
  - beam：每层所有候选（`children` 并集）。逐层分数不在轨迹记录里，这里只重放打分阶段
    （线性打分器 × 缓存特征，不走 env.step），并用 csv 里的 tiles_observed 校验；
  - 医生：视口覆盖的层 zc = min(z, z_target) 上相交的全部 tile（`pathogaze_to_grid.viewport_cells`
    算好的矩形，与 `human_metrics.episode_metrics` 同口径），只导出每块第一次覆盖的那一行。
"""
import argparse
import csv
import gzip
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

OUT_DIR = "records/2026-11-10-four-readers"
SLIDES = ["test_104", "test_090", "test_064"]
CFG = "configs/ppo_lnull.yaml"
WINDOW = (8, 0, 0)
ZOOM_IN = 4
T_LONG = 2000                 # 缩略图长边目标像素

ENV_KEYS = ("max_step", "success_reward", "step_penalty", "reward_mode", "shaping_weight",
            "shaping_dist_cap", "gamma_shaping", "levels", "target_offset", "obs_size",
            "tau_by_class", "start", "bundle_cache", "obs_mode", "feature_root", "encoder",
            "feature_store_mode")

TRAJ = {   # method -> (jsonl, csv, 选哪一行的条件)
    "bfs": ("results/traj35/bfs-lfull.jsonl", "results/traj35/bfs-lfull.csv"),
    "dagger": ("results/traj35/dagger-lfull-det.jsonl", "results/traj35/dagger-lfull-det.csv"),
    "ppo-defaults": ("results/traj35/ppo-lfull-det.jsonl", "results/traj35/ppo-lfull-det.csv"),
    "coarse-descent-k2": (
        "results/traj37/exhaustive-level-virchow2-c16val-Lnull-k2.jsonl",
        "records/2026-10-14-paper-gaps/policies/exhaustive-level-virchow2-c16val-Lnull-k2.csv"),
    "beam-b2": (
        "results/traj37/classifier-beam-virchow2-c16val-Lnull-b2.jsonl",
        "records/2026-10-14-paper-gaps/policies/classifier-beam-virchow2-c16val-Lnull-b2.csv"),
}
TUNED_CSV = "runs/2026-10-14-1703-tuned-A-lfull-s0/eval-final.csv"
HUMAN_EP = "records/2026-10-03-human-reference/human-episodes.csv"
HUMAN_SAMPLES = "results/human/pathogaze-samples.csv.gz"
HUMAN_SLIDES = "results/human/pathogaze-slides.csv"
TILE = 256


# ------------------------------------------------------------------ 环境

_ENV = {}


def get_env():
    """一个 feature 模式的 env（virchow2 缓存，只为 transition / children / 前景索引）。"""
    if "env" in _ENV:
        return _ENV["env"]
    from histogym.data.slide_dataset import dataset_for
    from histogym.envs.histo_env import HistoEnv
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with open(CFG) as f:
        cfg = yaml.safe_load(f)
    cfg["encoder"] = "virchow2"
    cfg["feature_store_mode"] = "mmap"
    ds = dataset_for(cfg, "val")
    kw = {k: cfg[k] for k in ENV_KEYS if k in cfg}
    img, xml = ds[0]
    env = HistoEnv(img, xml, cfg["tile_size"], cfg["result_path"], verbose=0,
                   slides=list(ds), labels=ds.labels, **kw)
    _ENV["env"] = env
    return env


def reset_env(slide, window=WINDOW):
    env = get_env()
    env.reset(options={"slide": slide, "window": tuple(window)})
    return env


def tile_of(pos):
    return (int(pos[0]), int(math.floor(pos[1])), int(math.floor(pos[2])))


def mag_of(z, z_t):
    return 20.0 * 2.0 ** (z - z_t)


# ------------------------------------------------------------------ A：缩略图 + 几何

def thumb_level(dz):
    """长边最接近 T_LONG 的 DeepZoom 层。"""
    best, bd = None, None
    for z, (w, h) in enumerate(dz.level_dimensions):
        d = abs(max(w, h) - T_LONG)
        if bd is None or d < bd:
            best, bd = z, d
    return best


def build_thumb(env, z):
    from PIL import Image
    w, h = env.dz.level_dimensions[z]
    n_x, n_y = env.dz.level_tiles[z]
    T = env.tile_size
    canvas = np.full((n_y * T, n_x * T, 3), 255, np.uint8)
    for ty in range(n_y):
        for tx in range(n_x):
            t = np.asarray(env.dz.get_tile(z, (tx, ty)).convert("RGB"))
            t = t[(1 if ty > 0 else 0):, (1 if tx > 0 else 0):][:T, :T]
            canvas[ty * T:ty * T + t.shape[0], tx * T:tx * T + t.shape[1]] = t
    return Image.fromarray(canvas[:h, :w])


def tissue_contours(img, max_pts=300):
    import cv2
    g = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if cv2.contourArea(c) > 0.0005 * m.size]
    eps = 0.5
    while True:
        simp = [cv2.approxPolyDP(c, eps, True) for c in cs]
        if sum(len(s) for s in simp) <= max_pts or eps > 200:
            break
        eps *= 1.3
    return [s.reshape(-1, 2).astype(float).round(1).tolist() for s in simp]


def tumour_polys(env, z):
    """肿瘤轮廓（level-z 像素 = 缩略图像素）。"""
    from shapely import affinity
    u = env.tumor_union_dz_all[env.z_target]
    k = 2.0 ** (z - env.z_target)
    u = affinity.scale(u, xfact=k, yfact=k, origin=(0, 0)).simplify(0.6)
    geoms = getattr(u, "geoms", [u])
    return [[[round(x, 1), round(y, 1)] for x, y in g.exterior.coords] for g in geoms
            if hasattr(g, "exterior") and not g.is_empty]


def cmd_geometry(out):
    geo = {}
    for s in SLIDES:
        env = reset_env(s)
        z = thumb_level(env.dz)
        img = build_thumb(env, z)
        img.save(os.path.join(out, f"thumb-{s}.png"), optimize=True)
        w, h = img.size
        T = env.tile_size
        geo[s] = {
            "thumb_w": w, "thumb_h": h, "thumb_level": z,
            "z_max": int(env.dz.level_count - 1), "z_target": int(env.z_target),
            "z_whole": int(env.z_whole), "z_init": int(env.window[0]), "tile_size": T,
            "thumb_px_per_level0_px": 2.0 ** (z - (env.dz.level_count - 1)),
            "level0_px_per_thumb_px": 2.0 ** ((env.dz.level_count - 1) - z),
            "tile_edge_thumb_px": {str(zz): T * 2.0 ** (z - zz)
                                   for zz in range(int(env.z_whole), int(env.z_target) + 1)},
            "tumour_polygons": tumour_polys(env, z),
            "tissue_polygons": tissue_contours(img),
            "label": env.labels.get(s) if hasattr(env, "labels") else None,
        }
        print(f"[A] {s}: thumb {w}x{h} (level {z}), tumour polys "
              f"{len(geo[s]['tumour_polygons'])}, tissue pts "
              f"{sum(len(p) for p in geo[s]['tissue_polygons'])}")
    with open(os.path.join(out, "geometry.json"), "w") as f:
        json.dump(geo, f)


# ------------------------------------------------------------------ B：轨迹 → 事件

def load_jsonl(path, slide, rep=0):
    with open(path) as f:
        for line in f:
            t = json.loads(line)
            if t["slide"] == slide and int(t.get("rep", 0)) == rep and t["window"] == "8 0 0":
                pos = [tuple(t["start"])] + [(s["z"], s["x"], s["y"]) for s in t["steps"]]
                return {"positions": [(int(p[0]), float(p[1]), float(p[2])) for p in pos],
                        "actions": [int(s["action"]) for s in t["steps"]],
                        "success": bool(t["success"])}
    raise KeyError((path, slide, rep))


def load_csv_traj(path, slide, mode, rep):
    d = pd.read_csv(path)
    r = d[(d.slide == slide) & (d["mode"] == mode) & (d.rep == rep)].iloc[0]
    pos = [tuple(float(v) for v in p.split(",")) for p in r["positions"].split(";")]
    return {"positions": [(int(p[0]), p[1], p[2]) for p in pos],
            "actions": [int(a) for a in str(r["actions"]).split()],
            "success": bool(r["success"])}


def record_observed(path, slide, **match):
    d = pd.read_csv(path)
    m = d[d.slide == slide]
    for k, v in match.items():
        m = m[m[k] == v]
    return int(m.iloc[0]["tiles_observed"])


def afterstate_tiles(env, pos):
    return [tile_of(env.transition(list(pos), a)) for a in range(6)]


def events_for(method, tr, env):
    """-> [(step, role, tile)]，按「先脚踩、后看到的」顺序。"""
    from histogym.policies._driver import children, window_level_tiles
    ev = []
    pos, acts = tr["positions"], tr["actions"]
    z_t = env.z_target
    name = env._slide_name()
    z_e = None
    if method == "coarse-descent-k2":
        z_e = max(z_t - 2, int(env.window[0]))
        tiles, _ = window_level_tiles(env, env.feature_store, name, z_e)
        ev += [(0, "scored", t) for t in tiles]
    if method.startswith("beam"):
        ev += [(0, "scored", t) for t in beam_scored(env, name, int(method.split("-b")[1]))]
    for i, p in enumerate(pos):
        t = tile_of(p)
        ev.append((i, "stepped", t))
        if method in ("dagger", "ppo-defaults") or method.startswith("ppo-tuned"):
            ev += [(i, "afterstate", a) for a in afterstate_tiles(env, p)]
        if z_e is not None and i < len(acts) and acts[i] == ZOOM_IN and z_e <= t[0] < z_t:
            ev += [(i, "scored", k) for k in children(env, t)]
    return ev


def beam_scored(env, name, b):
    from histogym.policies._driver import children, feature_rows
    from histogym.policies.classifiers import DepthScorers
    if "scorers" not in _ENV:
        _ENV["scorers"] = DepthScorers("results/classifiers", "virchow2")
    scorers = _ENV["scorers"]
    z_t = env.z_target
    beam = [(0.0, tile_of(env.agent_pos))]
    seen_all = []
    while beam and beam[0][1][0] < z_t:
        cands = []
        for _, t in beam:
            cands.extend(children(env, t))
        cands = list(dict.fromkeys(cands))
        if not cands:
            break
        X, fg = feature_rows(env.feature_store, name, cands[0][0], cands)
        s = scorers.for_depth(z_t - cands[0][0]).score(X)
        seen_all += cands
        order = [int(i) for i in np.argsort(-s, kind="stable") if fg[i]]
        beam = [(float(s[i]), cands[i]) for i in order[:b]]
    return seen_all


def tumour_tester(env):
    from shapely import prepared
    from shapely.geometry import box
    u = prepared.prep(env.tumor_union_dz_all[env.z_target])
    z_t, T = env.z_target, env.tile_size

    def on(z, x, y):
        f = 2.0 ** (z_t - z)
        return int(u.intersects(box(x * T * f, y * T * f, (x + 1) * T * f, (y + 1) * T * f)))
    return on


def geom_rect(geo, z, x, y):
    e = geo["tile_edge_thumb_px"][str(z)]
    W, H = geo["thumb_w"], geo["thumb_h"]
    return (round(min(x * e, W), 1), round(min(y * e, H), 1),
            round(min((x + 1) * e, W), 1), round(min((y + 1) * e, H), 1))


VT_COLS = ["slide", "source", "method", "reader", "experience", "mode", "step", "t_s", "role",
           "z", "x", "y", "k_rel", "mag", "px0", "py0", "px1", "py1", "on_tumour", "first_seen"]
EP_COLS = ["slide", "method", "reader", "experience", "mode", "success", "steps",
           "tiles_observed", "reached_loose", "reached_strict", "correct", "dwell_total_s",
           "tiles_observed_record", "match"]


def agent_rows(slide, method, tr, mode, geo, env, rec_obs, source):
    on = tumour_tester(env)
    z_t, z_w = env.z_target, env.z_whole
    seen, rows = set(), []
    for step, role, (z, x, y) in events_for(method, tr, env):
        fs = int((z, x, y) not in seen)
        seen.add((z, x, y))
        rows.append([slide, source, method, "", "", mode, step, "", role, z, x, y, z - z_w,
                     mag_of(z, z_t), *geom_rect(geo, z, x, y), on(z, x, y), fs])
    n_first = sum(r[-1] for r in rows)
    last = tr["positions"][-1]
    ep = [slide, method, "", "", mode, int(tr["success"]), len(tr["actions"]), n_first, "", "", "",
          "", rec_obs, "" if rec_obs is None else int(n_first == rec_obs)]
    return rows, ep, last, on


def human_samples(slide):
    s = pd.read_csv(HUMAN_SAMPLES)
    s = s[s.slide == slide]
    return s


def human_rows(slide, geo, env, ep_df):
    """每位读者每次阅读：覆盖 tile 的首次出现行 + 一行 episode。"""
    s = human_samples(slide)
    on = tumour_tester(env)
    z_t, z_w = env.z_target, env.z_whole
    from pathogaze_to_grid import dz_geometry
    sl = pd.read_csv(HUMAN_SLIDES).set_index("slide").loc[slide]
    G = dz_geometry(sl["width"], sl["height"])
    rows, eps = [], []
    for (reader, sess), g in s.groupby(["reader", "session"], sort=False):
        g = g.sort_values("t_ms", kind="stable").dropna(subset=["z"])
        meta = ep_df[(ep_df.reader == reader) & (ep_df.slide == slide)]
        if meta.empty:
            continue
        meta = meta.iloc[0]
        z = g["z"].values.astype(int)
        x, y = g["x"].values.astype(int), g["y"].values.astype(int)
        new = np.ones(len(g), bool)
        new[1:] = (z[1:] != z[:-1]) | (x[1:] != x[:-1]) | (y[1:] != y[:-1])
        seg = np.cumsum(new) - 1
        zc, xa, xb = g["zc"].values.astype(int), g["xa"].values.astype(int), g["xb"].values.astype(int)
        ya, yb = g["ya"].values.astype(int), g["yb"].values.astype(int)
        t = g["t_ms"].values
        grids, n_first, prev = {}, 0, None
        rr = []
        for i in range(len(g)):
            k = (zc[i], xa[i], xb[i], ya[i], yb[i])
            if k != prev and xb[i] >= xa[i] and yb[i] >= ya[i]:
                if zc[i] not in grids:
                    nx, ny = G["tiles"][zc[i]]
                    grids[zc[i]] = np.zeros((ny, nx), bool)
                blk = grids[zc[i]][ya[i]:yb[i] + 1, xa[i]:xb[i] + 1]
                ys, xs = np.nonzero(~blk)
                for dy, dx in zip(ys, xs):
                    tx, ty = int(xa[i] + dx), int(ya[i] + dy)
                    rr.append([slide, "pathogaze", "human", reader, meta["experience"], "",
                               int(seg[i]), round(t[i] / 1000.0, 3), "viewport", int(zc[i]), tx, ty,
                               int(zc[i]) - z_w, mag_of(zc[i], z_t),
                               *geom_rect(geo, int(zc[i]), tx, ty), on(int(zc[i]), tx, ty), 1])
                    n_first += 1
                blk[:] = True
            prev = k
        rows += rr
        eps.append([slide, "human", reader, meta["experience"], "", int(meta["reached_loose"]),
                    int(meta["steps"]), n_first, int(meta["reached_loose"]),
                    int(meta["reached_strict"]), meta["correct"], round(float(meta["time_s"]), 3),
                    int(meta["tiles_observed"]), int(n_first == int(meta["tiles_observed"]))])
    return rows, eps


def cmd_tiles(out):
    with open(os.path.join(out, "geometry.json")) as f:
        geo_all = json.load(f)
    ep_df = pd.read_csv(HUMAN_EP)
    vt, ep = [], []
    for s in SLIDES:
        env = reset_env(s)
        geo = geo_all[s]
        for method, (jl, cs) in TRAJ.items():
            tr = load_jsonl(jl, s)
            if method == "dagger" or method == "ppo-defaults":
                rec = record_observed(cs, s, mode="det", rep=0)
            elif method == "bfs":
                rec = record_observed(cs, s)
            else:
                rec = record_observed(cs, s)
            reset_env(s)
            rows, e, last, on = agent_rows(s, method, tr, "ref" if method in (
                "bfs", "coarse-descent-k2", "beam-b2") else "det", geo, env, rec, jl)
            vt += rows
            ep.append(e)
            check_last(s, method, tr, last, env, on)
        # tuned PPO：det + 若 det 失败而 sto 有成功，再导出最小 rep 的成功 sto
        t_all = pd.read_csv(TUNED_CSV)
        t_all = t_all[t_all.slide == s]
        todo = [("det", 0)]
        if not bool(t_all[(t_all["mode"] == "det")].iloc[0]["success"]):
            ok = t_all[(t_all["mode"] == "sto") & (t_all.success == 1)]
            if len(ok):
                todo.append(("sto", int(ok.rep.min())))
        for mode, rep in todo:
            tr = load_csv_traj(TUNED_CSV, s, mode, rep)
            rec = record_observed(TUNED_CSV, s, mode=mode, rep=rep)
            reset_env(s)
            name = "ppo-tuned" if mode == "det" else "ppo-tuned-sto"
            rows, e, last, on = agent_rows(s, name, tr, mode, geo, env, rec, TUNED_CSV)
            vt += rows
            ep.append(e)
            check_last(s, name, tr, last, env, on)
        reset_env(s)
        hr, he = human_rows(s, geo, env, ep_df)
        vt += hr
        ep += he
        print(f"[B] {s}: rows so far {len(vt)}")
    pd.DataFrame(vt, columns=VT_COLS).to_csv(os.path.join(out, "viewed-tiles.csv.gz"), index=False)
    pd.DataFrame(ep, columns=EP_COLS).to_csv(os.path.join(out, "episodes.csv"), index=False)


def check_last(slide, method, tr, last, env, on):
    """验收 ③：成功轨迹最后一步在肿瘤上且是 20×。"""
    if tr["success"]:
        z, x, y = tile_of(last)
        ok = on(z, x, y) == 1 and z == env.z_target
        if not ok:
            print(f"[B][WARN] {slide} {method}: 成功轨迹最后一步 on_tumour/mag 不满足 {last}")


# ------------------------------------------------------------------ D：预算曲线（见 cmd_budget）

def cmd_budget(out):
    import budget_curves
    budget_curves.run(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["geometry", "tiles", "budget", "all"])
    p.add_argument("--out", default=OUT_DIR)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd in ("geometry", "all"):
        cmd_geometry(a.out)
    if a.cmd in ("tiles", "all"):
        cmd_tiles(a.out)
    if a.cmd in ("budget", "all"):
        cmd_budget(a.out)


if __name__ == "__main__":
    main()
