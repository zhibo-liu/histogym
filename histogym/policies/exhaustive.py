"""`exhaustive` 参照（任务书 29 步骤 1，06 §6）：「算力无限」——用同一冻结编码器的 tile 级
分类器（`<enc>-tile.pkl`，逻辑回归）给窗口子树在 z_target 层的**全部前景 tile** 打分，
「跳到」最高分的 tile：`reset(options={"window"})` 后直接把 agent_pos 设成该 tile 的
半格位置 (i + 0.5, j + 0.5)（agent 站在那里看到的正是 tile (i, j)），只为用 env 自己的
`_compute_reward` 算成功判定。steps = 1，tiles_observed = 子树前景 tile 数。
"""

import numpy as np

from histogym.policies.classifiers import LinearScorer


class ExhaustivePolicy:
    name = "exhaustive"

    def __init__(self, scorer_path, store):
        self.scorer = LinearScorer(scorer_path)
        self.store = store

    def run(self, env, window, slide=None):
        env = env.unwrapped if hasattr(env, "unwrapped") else env
        opts = {"window": tuple(window)}
        if slide is not None:
            opts["slide"] = slide
        env.reset(options=opts)
        name = env._slide_name()
        z_t = env.z_target
        x_lo, x_hi, y_lo, y_hi = env._window_range(z_t)
        feats, idx = self.store.level_arrays(name, z_t)
        sub = idx[y_lo:y_hi + 1, x_lo:x_hi + 1]
        fg = sub >= 0
        n_fg = int(fg.sum())
        if n_fg == 0:
            return {"steps": 1, "return": 0.0, "success": False, "tiles_stepped": 1,
                    "tiles_observed": 0, "best_score": float("nan")}
        yy, xx = np.nonzero(fg)
        scores = self.scorer.score(feats[sub[yy, xx]])
        b = int(np.argmax(scores))
        i, j = x_lo + int(xx[b]), y_lo + int(yy[b])
        pos = [z_t, i + 0.5, j + 0.5]
        env.agent_pos = pos
        r = env._compute_reward(pos)
        return {"steps": 1, "return": float(r), "success": bool(env.success),
                "tiles_stepped": 1, "tiles_observed": n_fg,
                "best_score": float(scores[b]), "pick": f"{z_t} {i} {j}"}
