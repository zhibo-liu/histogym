"""`exhaustive-level` 参照（任务书 37-A）：在粗层穷举打分，再下钻。

参数 k（1 / 2 / 3）：
  1. 在窗口根；直接读 z_e = z_target − k 层（窗口比 k 浅时夹到窗口根层，k_eff = z_target − z_e）
     上窗口内**全部**前景 tile 的子树分类分数（depth k_eff 的模型，同 classifier-descent 的
     `DepthScorers`），每块都计入 tiles_observed；
  2. 按分数从高到低取候选 tile：沿 `transition` 图的最短路真的走过去（`walk_to_tile`），
     再像 classifier-descent 那样逐层给四个子格打分、ZOOM_IN、横移到最高分子格，下钻 k_eff 层
     到 z_target；
  3. 到 z_target 未成功且还有步数 / 预算：换次高分候选，重复 2，直到成功、`max_step` 截断或
     tiles_observed ≥ `budget`（默认 2,000；第 1 步的整层打分不受它拦——上限只封顶重试，
     实际块数如实计，`over_budget` = 第 1 步打完分就已 ≥ budget）。
与 classifier-descent 用同一套分类器文件、同一个 tiles_observed 计数器（脚踩 ∪ 打过分）。
"""

import numpy as np

from histogym.policies._driver import (ZOOM_IN, EpisodeDriver, children, feature_rows,
                                       goto_tile, walk_to_tile, window_level_tiles)
from histogym.policies.classifiers import DepthScorers


class ExhaustiveLevelPolicy:
    name = "exhaustive-level"

    def __init__(self, cls_root, encoder, store, k=2, budget=2000):
        self.scorers = DepthScorers(cls_root, encoder)
        self.store = store
        self.k = int(k)
        self.budget = int(budget)

    def _descend(self, drv, name, z_t):
        env = drv.env
        while not drv.done and drv.tile[0] < z_t:
            kids = children(env, drv.tile)
            if not kids:
                return
            X, fg = feature_rows(self.store, name, kids[0][0], kids)
            s = self.scorers.for_depth(z_t - kids[0][0]).score(X)
            s[~fg] = -np.inf
            drv.observe(kids)
            best = kids[int(np.argmax(s))]
            drv.step(ZOOM_IN)
            if drv.done:
                return
            goto_tile(drv, best[1], best[2])

    def run(self, env, window, slide=None):
        drv = EpisodeDriver(env, window, slide)
        env = drv.env
        name = env._slide_name()
        z_t = env.z_target
        z_e = max(z_t - self.k, int(env.window[0]))
        k_eff = z_t - z_e
        tiles, X = window_level_tiles(env, self.store, name, z_e)
        extra = {"k_eff": k_eff, "n_scored_level": len(tiles), "candidates_tried": 0,
                 "over_budget": 0}
        if not tiles:
            return drv.result(**extra)
        s = self.scorers.for_depth(k_eff).score(X)
        drv.observe(tiles)
        extra["over_budget"] = int(len(env._observed) >= self.budget)
        for i in np.argsort(-s, kind="stable"):
            if drv.done:
                break
            if extra["candidates_tried"] and len(env._observed) >= self.budget:
                break
            extra["candidates_tried"] += 1
            if not walk_to_tile(drv, tiles[int(i)]):
                continue
            self._descend(drv, name, z_t)
        return drv.result(**extra)
