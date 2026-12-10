"""任务书 45-B：把 candidates.csv 里 selected = 1 的轨迹渲染成视频 + 三帧胶片条，再拼六行 × 五列画廊。

    python scripts/render_strategies45.py --candidates records/<date>-learned-strategies/candidates.csv \\
        --inventory records/<date>-learned-strategies/inventory.csv \\
        --share records/<date>-learned-strategies/category-share.csv \\
        --video_dir videos/traj45 --gallery records/<date>-learned-strategies/gallery.png

每条：render_episode.py --side_panel --actions "<actions>" --frames_png（模型策略，带概率条）；
mp4 与高清三帧胶片条（`.frames.png`）在 videos/traj45/<类>/；画廊高清版 videos/traj45/gallery-hires.png，
仓库里放 < 200 KB 的缩略版。
"""
import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

NAMES = {"A": "Efficient", "B": "Step back, look again", "C": "Search near target magnification after a miss",
         "D": "Small lesion (micro / ITC)", "E": "Beats classifier descent", "F": "Coarse-to-fine"}
THUMB = "z_whole+2"


def out_base(video_dir, r):
    return os.path.join(video_dir, r["category"],
                        f"{r['category']}{int(r['rank']):02d}-{r['family']}-s{r['seed']}-L{r['L']}-{r['slide']}")


def render_one(r, inv, video_dir):
    base = out_base(video_dir, r)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    if os.path.exists(base + ".frames.png") and os.path.exists(base + ".mp4"):
        return base, "cached"
    i = inv[(inv.family == r["family"]) & (inv.run == r["run"])].iloc[0]
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    cmd = [sys.executable, "scripts/render_episode.py", "--config", i["config"], "--split", "val",
           "--window", f"{r['slide']} {r['window']}", "--policy", "model", "--model", i["checkpoint"],
           "--actions", str(r["actions"]), "--side_panel", "--thumb_level", THUMB, "--device", "cpu",
           "--set", "feature_store_mode=mmap", "--title", f"{r['family']} s{r['seed']} L{r['L']}",
           "--frames_png", base + ".png", "--out", base + ".mp4"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        return base, "FAIL " + p.stderr[-300:]
    return base, "ok"


def gallery(cand, video_dir, share, out_small, out_hires, hires_w=700, max_kb=190):
    """高清版 → out_hires；缩略版逐档缩小列宽 / 色数直到 < max_kb KB → out_small。"""
    gallery_one(cand, video_dir, share, out_hires, hires_w, None)
    for w, c in ((260, 24), (240, 16), (220, 16), (200, 12), (180, 12), (172, 12), (160, 10), (150, 8)):
        gallery_one(cand, video_dir, share, out_small, w, c)
        if os.path.getsize(out_small) < max_kb * 1024:
            break


def gallery_one(cand, video_dir, share, out, width, colors):
    sel = cand[cand.selected == 1]
    cats = [c for c in "ABCDEF" if c in set(sel.category)]
    font = ImageFont.load_default()
    if True:
        rows = []
        for c in cats:
            cells = []
            for _, r in sel[sel.category == c].sort_values("rank").iterrows():
                f = out_base(video_dir, r) + ".frames.png"
                if not os.path.exists(f):
                    continue
                im = Image.open(f).convert("RGB")
                im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
                lab = Image.new("RGB", (width, 34), "white")
                d = ImageDraw.Draw(lab)
                d.text((3, 2), f"{r['family']} s{r['seed']} L{r['L']}", fill="black", font=font)
                d.text((3, 17), f"{r['slide']} {r['label']} {int(r['steps'])} vs bfs {int(r['bfs_steps'])}",
                       fill="black", font=font)
                cell = Image.new("RGB", (width, im.height + 34), "white")
                cell.paste(lab, (0, 0))
                cell.paste(im, (0, 34))
                cells.append(cell)
            if not cells:
                continue
            sh = share[share.category == c]
            pct = 100 * sh.n_category_episodes.sum() / max(sh.n_success_episodes.sum(), 1)
            head = Image.new("RGB", (width * 5, 22), "#eeeeee")
            ImageDraw.Draw(head).text((4, 5), f"{c}  {NAMES[c]}  -  {pct:.0f}% of successful episodes (all PPO runs)",
                                      fill="black", font=font)
            row = Image.new("RGB", (width * 5, 22 + max(x.height for x in cells)), "white")
            row.paste(head, (0, 0))
            for j, cell in enumerate(cells):
                row.paste(cell, (j * width, 22))
            rows.append(row)
        if not rows:
            return
        g = Image.new("RGB", (width * 5, sum(r.height for r in rows)), "white")
        y = 0
        for r in rows:
            g.paste(r, (0, y))
            y += r.height
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        if colors:
            g.quantize(colors=colors, method=Image.MEDIANCUT, dither=Image.NONE).save(out, optimize=True)
        else:
            g.save(out, optimize=True)
        print("wrote", out, os.path.getsize(out) // 1024, "KB", g.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--share", required=True)
    ap.add_argument("--video_dir", default="videos/traj45")
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only_gallery", action="store_true")
    a = ap.parse_args()
    cand = pd.read_csv(a.candidates)
    inv = pd.read_csv(a.inventory)
    share = pd.read_csv(a.share)
    sel = cand[cand.selected == 1]
    if not a.only_gallery:
        with ThreadPoolExecutor(a.workers) as ex:
            for base, st in ex.map(lambda r: render_one(r, inv, a.video_dir), [r for _, r in sel.iterrows()]):
                print(st[:200], base)
    gallery(cand, a.video_dir, share, a.gallery, os.path.join(a.video_dir, "gallery-hires.png"))


if __name__ == "__main__":
    main()
