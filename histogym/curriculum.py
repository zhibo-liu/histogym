"""课程采样（任务书 32-E2，06 §15.3 F14）：SFL 式「可学习性」窗口采样。

`WindowSampler` 维护一个 (slide, L, window) 池（`splits/<set>-solvable.csv` 里属于训练切片的
全部可解窗口，八档 L 都在），训练 env 每次 reset 向它要一个窗口，episode 结束把成败报回来。

权重（Rutherford et al. 2024 的 learnability）：

    w_i = p_i · (1 − p_i)

`p_i` = 该窗口最近 `k`（= 8）次训练 episode 的成功率，初始 0.5。池里有两万多个窗口而一个
500k 步的 run 只有几万个 episode，绝大多数窗口见不到 8 次；还没有记录的那几格用**该窗口
所在 L 档的当前成功率** `p_L` 填：

    p_i = (s_i + (k − n_i) · p_L) / k            s_i / n_i = 该窗口最近 ≤ k 条里的成功数 / 条数
    p_L = (S_L + 0.5 · k) / (N_L + k)            S_L / N_L = 该档最近 `tier_window` 条里的成功数 / 条数

开始时 n_i = 0、N_L = 0，于是 p_i = p_L = 0.5（任务书的「初始 0.5」）。`p_L` 带 k 条 0.5 的
伪计数，某一档第一条失败不会把整档的权重打成 0。

`mix`：以该概率改成「先均匀抽一档 L，再在档内均匀抽窗口」（任务书 32 §3 #6：某档被抽成 0
时加 5% 均匀混合）。`auto_mix` 给了数值时，`log_row()` 发现上一个区间里有某档一条都没抽到
就把 `mix` 置成它（只升不降），并记下发生的步数。
"""

from collections import deque

import numpy as np


class WindowSampler:
    def __init__(self, table, slides=None, levels=None, k=8, tier_window=200, mix=0.0,
                 auto_mix=None):
        """table = {slide: {L: [(z_s, x0, y0), ...]}}（`load_windows_csv` 的输出）；
        slides 给了就只留这些切片；levels 给了就只留这些档（None = full 也是一档）。"""
        keep = None if slides is None else set(slides)
        self.items = []                      # [(slide, L, window)]
        for slide in sorted(table):
            if keep is not None and slide not in keep:
                continue
            for lv in sorted(table[slide], key=lambda v: (v is None, v or 0)):
                if levels is not None and lv not in levels:
                    continue
                for w in table[slide][lv]:
                    self.items.append((slide, lv, tuple(w)))
        if not self.items:
            raise ValueError("WindowSampler: 窗口池是空的")
        self.k = int(k)
        self.mix = float(mix)
        self.auto_mix = auto_mix
        self.mix_since = None                # auto_mix 生效时的 log 序号
        self.index = {it: i for i, it in enumerate(self.items)}
        self.tiers = sorted({it[1] for it in self.items}, key=lambda v: (v is None, v or 0))
        tier_id = {lv: j for j, lv in enumerate(self.tiers)}
        self.tier_of = np.array([tier_id[it[1]] for it in self.items], dtype=int)
        self.tier_members = [np.nonzero(self.tier_of == j)[0] for j in range(len(self.tiers))]
        n = len(self.items)
        self._hist = [None] * n              # 每个窗口最近 k 条成败（懒建 deque）
        self._s = np.zeros(n)                # 最近 ≤ k 条里的成功数
        self._n = np.zeros(n)                # 最近 ≤ k 条的条数
        self._tier_hist = [deque(maxlen=int(tier_window)) for _ in self.tiers]
        # 记账：上一个 log 区间里各档被抽到 / 成功的条数
        self._drawn = np.zeros(len(self.tiers), dtype=int)
        self._n_logs = 0

    # ---- 权重 ----

    def tier_rates(self):
        """-> p_L（每档一个数，带 k 条 0.5 的伪计数）。"""
        return np.array([(sum(h) + 0.5 * self.k) / (len(h) + self.k)
                         for h in self._tier_hist])

    def probs(self):
        """-> 每个窗口的 p_i。"""
        p_l = self.tier_rates()[self.tier_of]
        return (self._s + (self.k - self._n) * p_l) / self.k

    def weights(self):
        p = self.probs()
        return p * (1.0 - p)

    def tier_shares(self):
        """-> 各档在当前权重下被抽到的概率（含 mix）。"""
        w = self.weights()
        tot = w.sum()
        share = np.array([w[m].sum() for m in self.tier_members])
        share = share / tot if tot > 0 else np.full(len(self.tiers), 1.0 / len(self.tiers))
        return (1.0 - self.mix) * share + self.mix / len(self.tiers)

    # ---- env 调的两个接口 ----

    def sample(self, rng):
        """-> (slide, L, window)。rng = env.np_random。"""
        if self.mix > 0 and rng.random() < self.mix:
            members = self.tier_members[int(rng.integers(len(self.tiers)))]
            i = int(members[int(rng.integers(len(members)))])
        else:
            w = self.weights()
            tot = w.sum()
            if tot <= 0:
                i = int(rng.integers(len(self.items)))
            else:
                i = int(np.searchsorted(np.cumsum(w), rng.random() * tot, side="right"))
                i = min(i, len(self.items) - 1)
        self._drawn[self.tier_of[i]] += 1
        return self.items[i]

    def update(self, key, success):
        i = self.index[(key[0], key[1], tuple(key[2]))]
        h = self._hist[i]
        if h is None:
            h = self._hist[i] = deque(maxlen=self.k)
        h.append(bool(success))
        self._s[i] = sum(h)
        self._n[i] = len(h)
        self._tier_hist[self.tier_of[i]].append(bool(success))

    # ---- 记录 ----

    @staticmethod
    def tier_name(lv):
        return "full" if lv is None else str(lv)

    def log_row(self):
        """-> dict：上一个区间里各档被抽到的比例（`drawn_L<..>`）、当前权重下的份额
        （`share_L<..>`）、各档成功率 `p_L<..>`、`mix`；调用后区间计数清零。"""
        self._n_logs += 1
        drawn = self._drawn.astype(float)
        tot = drawn.sum()
        frac = drawn / tot if tot > 0 else drawn
        row = {"episodes": int(tot)}
        for lv, f, s, p in zip(self.tiers, frac, self.tier_shares(), self.tier_rates()):
            name = self.tier_name(lv)
            row[f"drawn_L{name}"] = float(f)
            row[f"share_L{name}"] = float(s)
            row[f"p_L{name}"] = float(p)
        if self.auto_mix and self.mix < self.auto_mix and tot > 0 and (drawn == 0).any():
            self.mix = float(self.auto_mix)
            self.mix_since = self._n_logs
        row["mix"] = self.mix
        self._drawn[:] = 0
        return row
