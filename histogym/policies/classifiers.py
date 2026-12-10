"""
tile / 子树分类器（任务书 29 步骤 1–2；06 §6 `exhaustive`、`classifier-descent`）。

标签口径（本模块唯一口径，与 25 探针的差别见下）：
  - 成功位置 = z_target 半格网格 {(i+0.5, j+0.5)} 上 overlap ≥ τ_class 的位置
    （`histogym.data.windows.success_positions`，与 BFS / measure_slides 同一段）。
  - agent 站在成功位置 (i+0.5, j+0.5) 时**看到的** tile 是 floor = (i, j)。所以
    「成功 tile」= (i, j)；depth d（z = z_target − d）层整数 tile (x, y) 为正 ⇔ 某个成功 tile
    满足 (i >> d, j >> d) = (x, y)（按 floor 的祖先关系）。
  - 与 25 探针（`subtree_positive`，按成功 box 的中心 (i+1, j+1) 落格）差半格：d = 0 时
    25 的正 tile 是 (i+1, j+1)，不是 agent 站上去看到的那格。参照策略按「看到的 tile」打分，
    所以这里用 floor 口径。

模型：StandardScaler + LogisticRegression(C=1, class_weight=balanced)（同 25 探针），存成
pickle：{"scaler", "clf", "w", "b", ...}；打分只用线性部分 score = x·w + b（与
`clf.decision_function(scaler.transform(x))` 相同）。
"""

import os
import pickle

import numpy as np

from histogym.data.windows import success_positions

MAX_DEPTH_MODEL = 4          # k = 0..4 ⇔ d = 4..0（L=5 的五层）；更深 d 用 pooled


def success_tiles(env, name=None):
    """-> (ti, tj) int 数组：z_target 层成功位置 agent 看到的 tile（floor）。"""
    sx, sy = success_positions(env, name)
    return (np.floor(sx).astype(int), np.floor(sy).astype(int))


def subtree_labels(ti, tj, d, n_x, n_y):
    """-> bool (n_y, n_x)：depth d 层每个整数 tile 的子树（floor 祖先口径）是否含成功 tile。"""
    out = np.zeros((n_y, n_x), dtype=bool)
    if len(ti) == 0:
        return out
    tx, ty = np.asarray(ti) >> int(d), np.asarray(tj) >> int(d)
    ok = (tx >= 0) & (tx < n_x) & (ty >= 0) & (ty < n_y)
    out[ty[ok], tx[ok]] = True
    return out


def model_path(root, encoder, kind):
    """kind: "tile" | "k0".."k4" | "pooled"。"""
    if kind == "tile":
        return os.path.join(root, f"{encoder}-tile.pkl")
    return os.path.join(root, f"{encoder}-subtree-{kind}.pkl")


class LinearScorer:
    """pickle 里的 scaler + LR 折成一个线性打分器。"""

    def __init__(self, path):
        with open(path, "rb") as f:
            m = pickle.load(f)
        self.meta = {k: v for k, v in m.items() if k not in ("scaler", "clf", "w", "b")}
        self.w = np.asarray(m["w"], dtype=np.float32)
        self.b = float(m["b"])

    def score(self, X):
        return np.asarray(X, dtype=np.float32) @ self.w + self.b


def fold_linear(scaler, clf):
    """StandardScaler + LR -> (w, b)：decision = ((x − μ) / σ)·c + c0 = x·(c/σ) + (c0 − μ·c/σ)。"""
    c = clf.coef_.ravel()
    w = c / scaler.scale_
    b = float(clf.intercept_[0] - np.dot(scaler.mean_, w))
    return w.astype(np.float32), b


class DepthScorers:
    """classifier-descent 用：depth d ∈ 0..4 用 k = 4 − d 的模型，更深用 pooled。"""

    def __init__(self, root, encoder):
        self.by_d = {}
        for k in range(MAX_DEPTH_MODEL + 1):
            self.by_d[MAX_DEPTH_MODEL - k] = LinearScorer(model_path(root, encoder, f"k{k}"))
        self.pooled = LinearScorer(model_path(root, encoder, "pooled"))

    def for_depth(self, d):
        return self.by_d.get(int(d), self.pooled)
