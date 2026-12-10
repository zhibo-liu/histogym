"""
窗口表的读写（06 §3.2，任务书 21-C / 21-D）。

两张表格式相同（`scripts/measure_slides.py` 生成）：
    slide, label, levels, z_s, x0, y0, bfs_steps
  - `splits/<set>-solvable.csv`     : 每张 slide 每档 L 的**全部可解窗口**，训练 reset 从这里抽
  - `splits/<set>-eval-windows.csv` : 每张每档最多 K 个固定评估窗口，评估按表轮询

`levels` 列空 / `null` / `None` 表示整张切片（L = None，论文里叫 full）。
v0.3.0 起测量表多两列 `z_init, L_full`（`L_full = z_target − z_root + 1`，z_root 是
full 的根层：start=whole 时 = z_whole），读表时忽略。
"""

import csv
import math

import numpy as np
import shapely

WINDOW_COLUMNS = ["slide", "label", "levels", "z_s", "x0", "y0", "bfs_steps"]
# v0.3.0（任务书 26 §5.3，06 §15.4 G1）：测量产出的表逐张多记 z_init、L_full（读表不需要）
WINDOW_COLUMNS_V3 = WINDOW_COLUMNS + ["z_init", "L_full"]


def parse_levels(value):
    if value is None:
        return None
    v = str(value).strip()
    return None if v in ("", "null", "None", "none") else int(v)


def load_windows_csv(path):
    """-> {slide: {levels: [(z_s, x0, y0), ...]}}（文件里的顺序）。"""
    table = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            lv = parse_levels(r.get("levels"))
            w = (int(r["z_s"]), int(r["x0"]), int(r["y0"]))
            table.setdefault(r["slide"], {}).setdefault(lv, []).append(w)
    return table


def flatten_windows(table, levels):
    """-> [(slide, (z_s, x0, y0)), ...]：某一档 L 的全部窗口，按 slide 名排序后展开。"""
    out = []
    for slide in sorted(table):
        for w in table[slide].get(levels, []):
            out.append((slide, w))
    return out


# ---------------- 成功位置（任务书 21-D 的测量口径，25-A 抽出来复用） ----------------

def tile_overlaps(union, n_x, n_y, T, offset=0.0):
    """返回 (xs, ys, ov)：union.bounds 范围内每个网格位置的 overlap（范围外视为 0，不返回）。
    offset=0 是整数网格 (i, j)；offset=0.5 是半格网格 (i+0.5, j+0.5)，后者是 agent
    在 z_init 以下真正能站的位置（04 §3.2 的教训，06 §1）。
    （v0.2.7 写在 scripts/measure_slides.py，任务书 25-A 移到这里，逻辑未改。）"""
    empty = (np.array([], float), np.array([], float), np.array([]))
    if union.is_empty:
        return empty
    minx, miny, maxx, maxy = union.bounds
    # 位置 i+offset 的 box = [(i+offset)T, (i+offset+1)T]；最大整数下标 n-1-ceil(offset)
    hi_x, hi_y = n_x - 1 - math.ceil(offset), n_y - 1 - math.ceil(offset)
    x0 = max(0, int(math.floor(minx / T)) - 1)
    y0 = max(0, int(math.floor(miny / T)) - 1)
    x1, y1 = min(hi_x, int(math.floor(maxx / T))), min(hi_y, int(math.floor(maxy / T)))
    if x1 < x0 or y1 < y0:
        return empty
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1), indexing="ij")
    xs = xs.ravel() + offset
    ys = ys.ravel() + offset
    boxes = shapely.box(xs * T, ys * T, xs * T + T, ys * T + T)
    shapely.prepare(union)
    ov = np.zeros(len(boxes))
    hit = shapely.intersects(union, boxes)
    if hit.any():
        ov[hit] = shapely.area(shapely.intersection(union, boxes[hit])) / (T * T)
    return xs, ys, ov


def target_overlaps(env, name=None):
    """-> (xs, ys, ov)：env 当前切片（给了 name 就先切到那张）z_target 层**半格网格**上
    每个位置与肿瘤并集的 overlap（口径同 `check_overlap(..., union=...)`，measure_slides）。"""
    if name is not None and name != env._slide_name():
        env._use_slide(env._slide_index(name))
    n_x, n_y = env.dz.level_tiles[env.z_target]
    return tile_overlaps(env.tumor_union_dz_all[env.z_target], n_x, n_y,
                         env.tile_size, offset=0.5)


def success_positions(env, name=None):
    """-> (xs, ys)：z_target 层半格网格上 overlap ≥ env.tau 的**成功位置**（坐标是
    i + 0.5 这种半格坐标），与 `scripts/measure_slides.py` 的候选窗口同一口径。
    τ 取 env 当前切片的（tau_by_class 时按类）。"""
    xs, ys, ov = target_overlaps(env, name)
    succ = ov >= env.tau
    return xs[succ], ys[succ]


def subtree_positive(sx, sy, d, n_x, n_y):
    """任务书 25-A 的探针标签：z = z_target − d 层整数 tile (x, y) 的子树在 z_target 层含
    至少一个成功位置 ⇔ 某个成功位置的中心 (sx + 0.5, sy + 0.5) 落在
    [x·2^d, (x+1)·2^d) × [y·2^d, (y+1)·2^d)。返回 bool (n_y, n_x)。"""
    out = np.zeros((n_y, n_x), dtype=bool)
    if len(sx) == 0:
        return out
    s = 2 ** int(d)
    tx = np.floor((np.asarray(sx) + 0.5) / s).astype(int)
    ty = np.floor((np.asarray(sy) + 0.5) / s).astype(int)
    ok = (tx >= 0) & (tx < n_x) & (ty >= 0) & (ty < n_y)
    out[ty[ok], tx[ok]] = True
    return out
