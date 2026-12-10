"""`classifier-descent` 参照（任务书 29 步骤 2；06 §6 原 `surprise` 行的「有监督下界」版本）。

只用 `transition` + 特征查表 + 分类器，不看标注：
  1. 在窗口根；每层给当前 tile 的四个子格（z+1 层、限在窗口内）打分——depth d = z_target − (z+1)
     用 `<enc>-subtree-k<4−d>.pkl`（d > 4 用 pooled）；背景子格（缓存里没有特征）不参选；
  2. ZOOM_IN，再用横移（`goto_tile`）走到最高分子格——每步都真的 `env.step`；
  3. 到 z_target 未成功：以已打分的 tile 为 frontier 做最佳优先——对当前 tile 的四邻格
     （UP / DOWN / LEFT / RIGHT，窗口内、未访问）用 tile 模型（d = 0）打分并入 frontier，
     走向 frontier 里分最高的格，直到成功或 `max_step` 截断。
tiles_observed = 脚踩 ∪ 打过分的 tile。
"""

import heapq

import numpy as np

from histogym.policies._driver import (ZOOM_IN, EpisodeDriver, children, feature_rows,
                                       goto_tile)
from histogym.policies.classifiers import DepthScorers


class ClassifierDescentPolicy:
    name = "classifier-descent"

    def __init__(self, cls_root, encoder, store):
        self.scorers = DepthScorers(cls_root, encoder)
        self.store = store

    def _score(self, name, tiles, d):
        X, fg = feature_rows(self.store, name, tiles[0][0], tiles)
        s = self.scorers.for_depth(d).score(X)
        s[~fg] = -np.inf
        return s

    def run(self, env, window, slide=None):
        drv = EpisodeDriver(env, window, slide)
        env = drv.env
        name = env._slide_name()
        z_t = env.z_target
        # 1–2：逐层下降
        while not drv.done and drv.tile[0] < z_t:
            kids = children(env, drv.tile)
            if not kids:
                break
            s = self._score(name, kids, z_t - kids[0][0])
            drv.observe(kids)
            best = kids[int(np.argmax(s))]
            drv.step(ZOOM_IN)
            if drv.done:
                break
            goto_tile(drv, best[1], best[2])
        # 3：z_target 上最佳优先
        if not drv.done and drv.tile[0] == z_t:
            x_lo, x_hi, y_lo, y_hi = env._window_range(z_t)
            n_x, n_y = env.dz.level_tiles[z_t]
            seen = {drv.tile}
            frontier = []
            while not drv.done:
                z, cx, cy = drv.tile
                nb = [(z, cx + dx, cy + dy) for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))]
                nb = [t for t in nb if x_lo <= t[1] <= x_hi and y_lo <= t[2] <= y_hi
                      and 0 <= t[1] < n_x and 0 <= t[2] < n_y and t not in seen]
                if nb:
                    s = self._score(name, nb, 0)
                    drv.observe(nb)
                    for t, v in zip(nb, s):
                        seen.add(t)
                        heapq.heappush(frontier, (-float(v), t))
                if not frontier:
                    break
                _, t = heapq.heappop(frontier)
                if not goto_tile(drv, t[1], t[2]) and not drv.done:
                    continue
        return drv.result()
