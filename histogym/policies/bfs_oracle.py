"""BFS 最短路作弊策略（06 §6，任务书 20-D）。

`greedy`（04 §5.4）只朝肿瘤最近点走，在肿瘤边缘两 tile 之间来回卡死（04 §12.2 第 3 条），
所以它不是上界。这里在 **`env.transition` 图**上做宽度优先搜索，找从当前位置到第一个
成功态的最短动作序列，`act()` 逐步弹出——步数就是这张切片（这个窗口）的**真上界**，
也是 `max_step` 规则和「可解性」统计的依据。

只用 `transition` + 多边形（06 §11 第 2 条）：
  - 状态 = `tuple(round(p, 2) for p in pos)`，即 04 §7 的半格网格
  - 成功态 = `z == z_target ∧ overlap ≥ tau`，overlap 走
    `check_overlap(..., union=env.tumor_union_dz_all[z])`
  - **不调 `_get_state`、不解码 tile、不动 `env.agent_pos`**
    （`transition` 在贴边时仍会 `dz.get_tile` 判断边角 tile 是否非矩形，那是运动学本身）

状态数超过 `max_states`（默认 500k）就返回「不可解（超限）」：`solvable is False`，
`act()` 退化成 STAY。
"""

import time
from collections import deque

from histogym.utils import coordination as Coor


class BFSPolicy:
    MAX_STATES = 500_000

    def __init__(self, env, max_states=None):
        # 接受被 Monitor 等 wrapper 包过的 env
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.max_states = self.MAX_STATES if max_states is None else int(max_states)
        self.plan = None            # 还没走的动作，list
        self.solvable = None        # True / False（超限或搜完都没有成功态）
        self.states_expanded = 0    # 出队的状态数
        self.states_seen = 0        # 进过 visited 的状态数
        self.seconds = 0.0
        self.plan_len = None        # 最短步数（找到时）

    # ---- 内部 ----

    @staticmethod
    def _key(pos):
        # 与 env.step 一样把 x, y round 到 2 位；z 保持 int（dz.level_tiles 要整数下标）
        return (int(pos[0]), round(pos[1], 2), round(pos[2], 2))

    def _is_success(self, pos):
        env = self.env
        z = int(pos[0])
        if z != env.z_target:
            return False
        _, _, ratio = Coor.check_overlap(env.segment_dz_all[z], pos[1], pos[2],
                                         env.tile_size, union=env.tumor_union_dz_all[z])
        return ratio >= env.tau

    def search(self, start=None):
        """从 start（默认 env.agent_pos）BFS 到最近的成功态，返回动作 list 或 None。"""
        env = self.env
        start = self._key(env.agent_pos if start is None else start)
        t0 = time.perf_counter()
        self.states_expanded = 0

        # v0.3.5（任务书 32-I）：terminate_on="declare" 时到了成功态还要再 STAY 一步声明
        declare = getattr(env, "terminate_on", "touch") == "declare"
        if self._is_success(start):
            self.seconds = time.perf_counter() - t0
            self.solvable, self.plan_len, self.states_seen = True, int(declare), 1
            return [env.STAY] if declare else []

        parent = {start: None}      # state -> (prev_state, action)
        q = deque([start])
        goal = None
        while q:
            s = q.popleft()
            self.states_expanded += 1
            for a in range(env.n_actions):
                t = self._key(env.transition(list(s), a))
                if t in parent:
                    continue
                parent[t] = (s, a)
                if self._is_success(t):
                    goal = t
                    q.clear()
                    break
                q.append(t)
                if len(parent) >= self.max_states:
                    q.clear()
                    break
            if goal is not None:
                break

        self.seconds = time.perf_counter() - t0
        self.states_seen = len(parent)
        if goal is None:
            self.solvable = False   # 搜完（或超 max_states）都没有成功态
            self.plan_len = None
            return None

        actions = []
        cur = goal
        while parent[cur] is not None:
            prev, a = parent[cur]
            actions.append(a)
            cur = prev
        actions.reverse()
        if declare:
            actions.append(env.STAY)
        self.solvable, self.plan_len = True, len(actions)
        return actions

    # ---- 策略接口 ----

    def reset(self):
        """episode 之间调用：忘掉已算好的路（下次 act 从当前位置重新搜）。"""
        self.plan = None

    def act(self, obs=None) -> int:
        env = self.env
        if self.plan is None:
            self.plan = self.search()
        if not self.plan:           # None（不可解）或已走完
            return env.STAY
        return self.plan.pop(0)
