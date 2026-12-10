"""`classifier-beam` 参照（任务书 37-A）：classifier-descent 的束版。

参数 b（2 / 4 / 8）：
  1. 束 = {窗口根 tile}；每层把束内每个 tile 的四个子格（窗口内）全部打分（≤ 4b 个候选；
     depth d = z_target − z 的子树模型，同 classifier-descent 的 `DepthScorers`；背景子格不参选），
     保留分数最高的 b 个，直到 z_target；打过分的 tile 全部计入 tiles_observed；
  2. 到 z_target：按分数从高到低取束内 tile，沿 `transition` 图的最短路真的走过去
     （`walk_to_tile`；与 06 §15.3 F7 绝对跳转同口径——步数 = 实际走的路径，受 `max_step` 截断）；
     第一个就成功时 `picks` = 1。未成功且还有步数就走向束内下一个，直到成功或截断。
     `first_pick_success` = 只看束内最高分那一个 tile 的结果（任务书的字面口径）。
与 classifier-descent 用同一套分类器文件、同一个 tiles_observed 计数器。
"""

import numpy as np

from histogym.policies._driver import EpisodeDriver, children, feature_rows, walk_to_tile
from histogym.policies.classifiers import DepthScorers


class ClassifierBeamPolicy:
    name = "classifier-beam"

    def __init__(self, cls_root, encoder, store, beam=4):
        self.scorers = DepthScorers(cls_root, encoder)
        self.store = store
        self.beam = int(beam)

    def run(self, env, window, slide=None):
        drv = EpisodeDriver(env, window, slide)
        env = drv.env
        name = env._slide_name()
        z_t = env.z_target
        beam = [(0.0, drv.tile)]
        while beam and beam[0][1][0] < z_t:
            cands = []
            for _, t in beam:
                cands.extend(children(env, t))
            cands = list(dict.fromkeys(cands))
            if not cands:
                beam = []
                break
            X, fg = feature_rows(self.store, name, cands[0][0], cands)
            s = self.scorers.for_depth(z_t - cands[0][0]).score(X)
            drv.observe(cands)
            order = [int(i) for i in np.argsort(-s, kind="stable") if fg[i]]
            beam = [(float(s[i]), cands[i]) for i in order[:self.beam]]
        extra = {"picks": 0, "first_pick_success": 0, "beam_final": len(beam)}
        for _, t in beam:
            if drv.done:
                break
            extra["picks"] += 1
            walk_to_tile(drv, t)
            if extra["picks"] == 1:
                extra["first_pick_success"] = int(drv.success)
        return drv.result(**extra)
