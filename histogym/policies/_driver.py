"""
参照策略的公共部分（任务书 29）：`EpisodeDriver` 包一层 env.step，记 return / 成败 / 终止；
`goto_tile` 在同层用横移走到目标 tile。所有移动都真的 `env.step`（步数与 `max_step` 截断
与 RL 同口径），打过分但没踩的 tile 用 `env.observe_tiles` 计入 tiles_observed。
"""

import math

UP, DOWN, LEFT, RIGHT, ZOOM_IN, ZOOM_OUT, STAY = range(7)


def tile_of(pos):
    return (int(pos[0]), int(math.floor(pos[1])), int(math.floor(pos[2])))


class EpisodeDriver:
    def __init__(self, env, window, slide=None):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        opts = {"window": tuple(window)}
        if slide is not None:
            opts["slide"] = slide
        self.obs, self.info = self.env.reset(options=opts)
        self.ret, self.steps = 0.0, 0
        self.done, self.success = False, False
        self.actions = []

    @property
    def pos(self):
        return list(self.env.agent_pos)

    @property
    def tile(self):
        return tile_of(self.env.agent_pos)

    def step(self, a):
        if self.done:
            return True
        self.obs, r, term, trunc, self.info = self.env.step(int(a))
        self.ret += float(r)
        self.steps += 1
        self.actions.append(int(a))
        self.success = bool(self.info["is_success"])
        self.done = bool(term or trunc)
        return self.done

    def observe(self, tiles):
        self.env.observe_tiles(tiles)

    def result(self, **extra):
        out = {"steps": self.steps, "return": self.ret, "success": self.success,
               "tiles_stepped": len(self.env._visited),
               "tiles_observed": len(self.env._observed)}
        out.update(extra)
        return out


def goto_tile(drv, tx, ty):
    """同层横移到 floor = (tx, ty)。走不动（窗口边 / 边角 no-op）就返回 False。"""
    env = drv.env
    while not drv.done:
        z, cx, cy = drv.tile
        if (cx, cy) == (tx, ty):
            return True
        if cx != tx:
            a = RIGHT if tx > cx else LEFT
        else:
            a = DOWN if ty > cy else UP
        nxt = tile_of(env.transition(drv.pos, a))
        if nxt == drv.tile:
            # 这个方向是 no-op：换另一个轴试一次
            if cy != ty and a in (LEFT, RIGHT):
                a = DOWN if ty > cy else UP
                nxt = tile_of(env.transition(drv.pos, a))
            if nxt == drv.tile:
                return False
        drv.step(a)
    return drv.tile[1:] == (tx, ty)


def children(env, tile):
    """tile (z, x, y) 的四个子格 (z+1, 2x+a, 2y+b)，限在 z+1 层网格与窗口内。"""
    z, x, y = tile
    n_x, n_y = env.dz.level_tiles[z + 1]
    x_lo, x_hi, y_lo, y_hi = env._window_range(z + 1)
    out = []
    for b in (0, 1):
        for a in (0, 1):
            cx, cy = 2 * x + a, 2 * y + b
            if (0 <= cx < n_x and 0 <= cy < n_y and x_lo <= cx <= x_hi
                    and y_lo <= cy <= y_hi):
                out.append((z + 1, cx, cy))
    return out


def feature_rows(store, name, z, tiles):
    """-> (feats (n, D) float32 或 None 行, fg mask)。背景 tile（缓存里没有）fg = False。"""
    import numpy as np
    feats, idx = store.level_arrays(name, z)
    n_y, n_x = idx.shape
    rows = np.array([idx[min(max(t[2], 0), n_y - 1), min(max(t[1], 0), n_x - 1)]
                     for t in tiles], dtype=int)
    fg = rows >= 0
    X = np.zeros((len(tiles), feats.shape[1]), dtype=np.float32)
    if fg.any():
        X[fg] = feats[rows[fg]].astype(np.float32)
    return X, fg


def plan_to_tile(env, start, target, max_states=200_000, pad=2, time_limit=None):
    """v0.3.11（任务书 37-A）：`env.transition` 图上从 start（pos）到「floor = target (z, x, y)」
    的最短动作序列（BFS；状态键同 BFSPolicy）。搜索限在 start 与 target 之间的走廊里
    （各层上两者投影的包围盒外扩 pad 格、层号夹在两者之间），走廊里搜不到再不限走廊搜一次。
    已在目标 tile 上返回 []；到不了返回 None。只用 transition，不动 env.agent_pos。
    v0.3.12（任务书 39-A）：time_limit = 墙钟秒（两轮走廊 / 不限走廊合计）；每扩展 1,000 个状态
    查一次 time.monotonic()，超时返回 None。默认 None = 不限时，行为与之前逐位相同。"""
    import time
    from collections import deque
    deadline = None if time_limit is None else time.monotonic() + float(time_limit)
    tz, tx, ty = int(target[0]), int(target[1]), int(target[2])

    def key(p):
        return (int(p[0]), round(p[1], 2), round(p[2], 2))

    s0 = key(start)
    if tile_of(s0) == (tz, tx, ty):
        return []
    z_lo, z_hi = min(s0[0], tz), max(s0[0], tz)

    def box(z):
        f = 2.0 ** (z - tz)
        g = 2.0 ** (z - s0[0])
        xs = (tx * f, (tx + 1) * f, s0[1] * g, (s0[1] + 1) * g)
        ys = (ty * f, (ty + 1) * f, s0[2] * g, (s0[2] + 1) * g)
        return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad

    for corridor in (True, False):
        boxes = {z: box(z) for z in range(z_lo, z_hi + 1)} if corridor else None
        parent = {s0: None}
        q = deque([s0])
        goal = None
        n_exp = 0
        while q and goal is None:
            s = q.popleft()
            n_exp += 1
            if deadline is not None and n_exp % 1000 == 0 and time.monotonic() > deadline:
                return None
            for a in range(env.n_actions):
                t = key(env.transition(list(s), a))
                if t in parent:
                    continue
                if boxes is not None:
                    b = boxes.get(t[0])
                    if b is None or not (b[0] <= t[1] <= b[1] and b[2] <= t[2] <= b[3]):
                        continue
                parent[t] = (s, a)
                if tile_of(t) == (tz, tx, ty):
                    goal = t
                    break
                q.append(t)
            if len(parent) >= max_states:
                break
        if goal is not None:
            actions = []
            cur = goal
            while parent[cur] is not None:
                cur, a = parent[cur]
                actions.append(a)
            return actions[::-1]
    return None


def walk_to_tile(drv, target):
    """按 `plan_to_tile` 的最短路真的 `env.step` 走到 target tile（与 06 §15.3 F7 绝对跳转
    同口径：途经 tile 进 tiles_stepped / tiles_observed，步数计入 max_step）。
    -> True = 站在 target 上；False = 到不了，或途中 episode 结束（成功 / 截断）。"""
    plan = plan_to_tile(drv.env, drv.pos, target)
    if plan is None:
        return False
    for a in plan:
        if drv.step(a):
            return False
    return drv.tile == (int(target[0]), int(target[1]), int(target[2]))


def window_level_tiles(env, store, name, z):
    """窗口在第 z 层的全部前景 tile -> (tiles [(z, x, y)], feats (n, D) float32)。"""
    import numpy as np
    x_lo, x_hi, y_lo, y_hi = env._window_range(z)
    feats, idx = store.level_arrays(name, z)
    sub = idx[y_lo:y_hi + 1, x_lo:x_hi + 1]
    yy, xx = np.nonzero(sub >= 0)
    tiles = [(int(z), int(x_lo + x), int(y_lo + y)) for x, y in zip(xx, yy)]
    rows = sub[yy, xx]
    order = np.argsort(rows, kind="stable")          # h5 / mmap 花式索引要递增
    X = np.zeros((len(tiles), feats.shape[1]), dtype=np.float32)
    if len(tiles):
        X[order] = np.asarray(feats[rows[order]], dtype=np.float32)
    return tiles, X
