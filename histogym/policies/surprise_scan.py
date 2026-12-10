"""`surprise-scan (PathNavigate-style, re-implemented)`（任务书 29 §5 F16，06 §15.3 F16）。

不看标注、不用分类器；只用编码器特征 + 一个在线重构记忆：
  - 每个 episode 新建一个 2 层 MLP（D → 256 → D，ReLU），重构输入特征；
    **surprise(tile) = 该 tile 送入前的重构损失（Huber）对参数的梯度范数**；每看一格
    （算完 surprise 后）用该格做一次 Adam 更新（lr 1e-3）。起步先在窗口根 tile 的特征上
    预热 `WARMUP` 次（根 tile 本就在视野里；不预热时第一格总是最「惊讶」）。
  - 扫描层：L < full 时 = 根 tile 的四个子格；full 时 = z_init 层的全部 tile。ZOOM_IN 到
    扫描层后按蛇形顺序横移扫一遍（每步真的 `env.step`），前景格记 surprise。
  - 阈值 = 扫描层已看 tile 的 μ + λσ；超过阈值的格按 surprise 降序、以 transition 距离
    （同层横移步数 = 曼哈顿距离）≤ 1 做 NMS 取 ROI。一个都不超过时，全部扫描格按 surprise
    降序作 ROI（否则 L < full 只有 4 个格时 λ ≥ 2 永远不触发）。
  - 逐个 ROI：回到扫描层、横移到 ROI、ZOOM_IN；此后每层给当前 tile 的四个子格算 surprise
    （打分不踩格），走到最高的子格再 ZOOM_IN，直到 z_target；未成功换下一个 ROI；
    `max_step` 用完为止。
tiles_observed = 脚踩 ∪ 打过分的 tile。
"""

import numpy as np
import torch
import torch.nn as nn

from histogym.policies._driver import (ZOOM_IN, ZOOM_OUT, EpisodeDriver, children,
                                       feature_rows, goto_tile)

WARMUP = 10


class SurpriseMemory:
    def __init__(self, dim, hidden=256, lr=1e-3, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        with torch.no_grad():
            for m in self.net:
                if isinstance(m, nn.Linear):
                    bound = 1.0 / np.sqrt(m.in_features)
                    m.weight.uniform_(-bound, bound, generator=g)
                    m.bias.uniform_(-bound, bound, generator=g)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.loss = nn.HuberLoss()

    def surprise(self, x, update=True):
        """-> 送入前的梯度范数；update 时再用这个梯度走一步。"""
        x = torch.as_tensor(np.asarray(x, dtype=np.float32)).unsqueeze(0)
        self.opt.zero_grad()
        loss = self.loss(self.net(x), x)
        loss.backward()
        gn = torch.sqrt(sum((p.grad ** 2).sum() for p in self.net.parameters())).item()
        if update:
            self.opt.step()
        return gn


def snake_order(x_lo, x_hi, y_lo, y_hi):
    out = []
    for r, y in enumerate(range(y_lo, y_hi + 1)):
        xs = range(x_lo, x_hi + 1) if r % 2 == 0 else range(x_hi, x_lo - 1, -1)
        out.extend((x, y) for x in xs)
    return out


class SurpriseScanPolicy:
    name = "surprise-scan"

    def __init__(self, store, lam=2.0, seed=0):
        self.store = store
        self.lam = float(lam)
        self.seed = seed
        torch.set_num_threads(1)

    def _feat(self, name, tiles):
        return feature_rows(self.store, name, tiles[0][0], tiles)

    def run(self, env, window, slide=None):
        drv = EpisodeDriver(env, window, slide)
        env = drv.env
        name = env._slide_name()
        z_t = env.z_target
        root = drv.tile
        X0, fg0 = self._feat(name, [root])
        mem = SurpriseMemory(X0.shape[1], seed=self.seed)
        if fg0[0]:
            for _ in range(WARMUP):
                mem.surprise(X0[0])

        # 扫描层
        z_scan = env.STATE_D if env.levels is None else root[0] + 1
        z_scan = min(max(z_scan, root[0] + 1), z_t)
        while not drv.done and drv.tile[0] < z_scan:
            drv.step(ZOOM_IN)
        scores = {}
        if not drv.done:
            x_lo, x_hi, y_lo, y_hi = env._window_range(z_scan)
            if env.levels is not None:
                kids = children(env, root)
                xs = [t[1] for t in kids]
                ys = [t[2] for t in kids]
                x_lo, x_hi, y_lo, y_hi = min(xs), max(xs), min(ys), max(ys)
            order = snake_order(x_lo, x_hi, y_lo, y_hi)
            # 先走到蛇形起点，再逐格扫
            for tx, ty in order:
                if drv.done:
                    break
                if not goto_tile(drv, tx, ty):
                    continue
                t = drv.tile
                X, fg = self._feat(name, [t])
                if fg[0] and t not in scores:
                    scores[t] = mem.surprise(X[0])
        # ROI
        rois = []
        if scores:
            v = np.array(list(scores.values()))
            thr = v.mean() + self.lam * v.std()
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            above = [t for t, s in ranked if s > thr]
            for t in above:
                if all(abs(t[1] - r[1]) + abs(t[2] - r[2]) > 1 for r in rois):
                    rois.append(t)
            n_above = len(rois)
            # 超阈值的 ROI 用完后 max_step 还有剩：其余扫描格按 surprise 降序接着试（同一 NMS）
            for t, _ in ranked:
                if t not in rois and all(abs(t[1] - r[1]) + abs(t[2] - r[2]) > 1
                                         for r in rois[:n_above]):
                    rois.append(t)
        for roi in rois:
            if drv.done:
                break
            while not drv.done and drv.tile[0] > z_scan:
                drv.step(ZOOM_OUT)
            if drv.done or not goto_tile(drv, roi[1], roi[2]):
                continue
            while not drv.done and drv.tile[0] < z_t:
                kids = children(env, drv.tile)
                best = None
                if kids:
                    X, fg = self._feat(name, kids)
                    drv.observe(kids)
                    s = np.full(len(kids), -np.inf)
                    for i in np.flatnonzero(fg):
                        s[i] = mem.surprise(X[i])
                    best = kids[int(np.argmax(s))] if np.isfinite(s).any() else None
                drv.step(ZOOM_IN)
                if drv.done:
                    break
                if best is not None:
                    goto_tile(drv, best[1], best[2])
        return drv.result(n_scan=len(scores))
