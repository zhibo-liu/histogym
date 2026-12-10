"""
贪心作弊策略（v0.2.6 起叫 greedy，原名 oracle），docs/04-env-diagnosis.md §5.4、06 §6。

**不再当上界**：它只朝最近点走，没有「朝 overlap 更大的邻格走」的分支，在肿瘤边缘
两 tile 之间来回卡死（04 §12.2 第 3 条）。上界用 histogym.policies.bfs_oracle.BFSPolicy。

用 env 的肿瘤标注并集 `tumor_union_dz_all` 导航，给出「这张切片最短大约要几步」。
它是**上界参照 / 测量工具**，不是 agent 的一部分：读的是 agent 看不到的标注。

每步：
  u = tumor_union_dz_all[z]；p = 当前 tile 中心 ((x+0.5)T, (y+0.5)T)
  if tile 与 u 相交（overlap > 0）and z < z_target:  ZOOM_IN
  else:
      q = u 上离 p 最近的点（shapely.ops.nearest_points(u, p)）
      dx = q.x − p.x, dy = q.y − p.y
      沿 |dx|,|dy| 较大的轴走一步（相等取 x）
"""

from shapely.geometry import Point
from shapely.ops import nearest_points

from histogym.utils import coordination as Coor


class GreedyPolicy:
    def __init__(self, env):
        # 接受被 Monitor 等 wrapper 包过的 env
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env

    def act(self, obs=None) -> int:
        env = self.env
        z, x, y = env.agent_pos
        T = env.tile_size
        u = env.tumor_union_dz_all[z]

        box = Coor.get_tile_box(x, y, T)
        overlap = (not u.is_empty) and u.intersects(box) and u.intersection(box).area > 0
        if overlap and z < env.z_target:
            return env.ZOOM_IN

        p = Point((x + 0.5) * T, (y + 0.5) * T)
        q, _ = nearest_points(u, p)
        dx, dy = q.x - p.x, q.y - p.y
        if abs(dx) >= abs(dy):
            return env.RIGHT if dx >= 0 else env.LEFT
        return env.DOWN if dy >= 0 else env.UP


# v0.2.6 改名，旧名保留一版（任务书 20-D）
OraclePolicy = GreedyPolicy
