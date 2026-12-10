"""
固定窗口表上的评估（06 §3.2、§9）。任务书 25-B 从 `scripts/train_ppo.py` 的
`WindowEvalCallback`（22-A）里抽出来：训练时的 callback 和离线的 `scripts/eval_model.py`
调的是**同一段代码**。

起点固定 ⇒ deterministic 时每个 (slide, window) 只有一条轨迹；stochastic 时每个窗口
采 `n_repeat` 条。`run_window_episode` 除 callback 要的四个数外，还记下逐步动作与位置
（诊断用，callback 不写进 csv）。

v0.3.2（任务书 29 §5 F1 / F8 / F17，06 §15.3）：
  - 每条 episode 多记 `tiles_stepped` / `tiles_observed`（`tiles_viewed` = stepped 的别名）、
    `partial`（episode 内在 z_target 层到过的最大 overlap；没到过 z_target 记 0）、
    `seconds`（整条 episode 的墙钟；其中 `policy_seconds` 策略前向、`env_seconds` env.step）、逐步 `rewards` / `overlaps`（轨迹 JSONL 用）；
  - `summarize` 多出 `success@N`（N ∈ {10, 25, 50}：前 N 步内成功的比例；max_step < N 时 NaN）、
    `pass^k`（k = n_repeat > 1：同窗口 k 条全成功的窗口比例）、`partial`、
    `latency_step_ms` / `latency_ep_s`、`tiles_stepped_mean` / `tiles_observed_mean`；
  - 模型可以是 PPO / DQN / QR-DQN / RecurrentPPO（sb3 / sb3-contrib）或任何有
    `predict(obs, deterministic)` 的对象。RecurrentPPO 逐步传 LSTM 状态；DQN 类
    （有 `exploration_rate`）的 stochastic 口径 = ε-greedy，ε 固定 `DQN_STO_EPS` = 0.05；
  - `sticky_eps`（F17 sticky det）：每步以该概率换成均匀随机动作（rng 由调用方给）。
"""

import time
from contextlib import contextmanager

import numpy as np

EPISODE_FIELDS = ["timesteps", "slide", "window", "rep", "success", "steps",
                  "return", "tiles_viewed", "tiles_stepped", "tiles_observed", "partial"]

SUCCESS_AT_STEPS = (10, 25, 50)   # 06 §15.3 F8
DQN_STO_EPS = 0.05                # DQN / QR-DQN 的 stochastic 口径（任务书 29 §2 步骤 3）


def is_recurrent(model):
    return hasattr(model, "policy") and type(model).__name__ == "RecurrentPPO"


@contextmanager
def sto_exploration(model, deterministic):
    """DQN 类模型 stochastic 评估时把 exploration_rate 固定为 DQN_STO_EPS，结束后还原。"""
    if deterministic or not hasattr(model, "exploration_rate"):
        yield
        return
    old = model.exploration_rate
    model.exploration_rate = DQN_STO_EPS
    try:
        yield
    finally:
        model.exploration_rate = old


def run_window_episode(model, env, name, window, deterministic, sticky_eps=0.0, rng=None):
    """在 env 上从 (name, window) 的窗口根跑一条 episode。
    -> dict(success, steps, return, tiles_viewed, tiles_stepped, tiles_observed, partial,
    seconds, actions, positions, rewards, overlaps)；positions 含起点，长度 = steps + 1。"""
    t0 = time.perf_counter()
    obs, info = env.reset(options={"slide": name, "window": tuple(window)})
    base = env.unwrapped
    ret, steps, partial = 0.0, 0, 0.0
    actions, positions = [], [tuple(base.agent_pos)]
    rewards, overlaps = [], []
    shapings, phis = [], []           # v0.3.8（任务书 34-A）：逐步 shaping 项与 Φ(s')
    recurrent = is_recurrent(model)
    state, start = None, np.ones((1,), dtype=bool)
    t_pol = t_env = 0.0
    with sto_exploration(model, deterministic):
        while True:
            tp = time.perf_counter()
            if recurrent:
                action, state = model.predict(obs, state=state, episode_start=start,
                                              deterministic=deterministic)
                start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
            action = int(np.asarray(action).reshape(-1)[0])
            if sticky_eps > 0 and rng is not None and rng.random() < sticky_eps:
                action = int(rng.integers(base.n_actions))
            te = time.perf_counter()
            t_pol += te - tp
            obs, r, term, trunc, info = env.step(action)
            t_env += time.perf_counter() - te
            ret += float(r)
            steps += 1
            actions.append(action)
            positions.append(tuple(info["pos"]))
            rewards.append(float(r))
            overlaps.append(float(info["overlap"]))
            shapings.append(float(info.get("shaping", 0.0)))
            phis.append(float(info.get("phi", 0.0)))
            if int(info["pos"][0]) == base.z_target:
                partial = max(partial, float(info["overlap"]))
            if term or trunc:
                return {"success": bool(info["is_success"]), "steps": steps, "return": ret,
                        "tiles_viewed": int(info["tiles_viewed"]),
                        "tiles_stepped": int(info.get("tiles_stepped", info["tiles_viewed"])),
                        "tiles_observed": int(info.get("tiles_observed",
                                                       info["tiles_viewed"])),
                        "partial": partial, "seconds": time.perf_counter() - t0,
                        "policy_seconds": t_pol, "env_seconds": t_env,
                        "actions": actions, "positions": positions,
                        "rewards": rewards, "overlaps": overlaps,
                        "shapings": shapings, "phis": phis}


def evaluate_windows(model, env, windows, deterministic, n_repeat=1, timesteps=0,
                     sticky_eps=0.0, rng=None):
    """windows = [(slide, (z_s, x0, y0)), ...] -> (rows, per_window)。
    rows 一行一个 episode（EPISODE_FIELDS + actions / positions / rewards / overlaps /
    seconds），per_window 是每个窗口 n_repeat 条的 success 列表（success@k、pass^k 用）。"""
    rows, per_window = [], []
    for name, w in windows:
        reps = [run_window_episode(model, env, name, w, deterministic, sticky_eps, rng)
                for _ in range(n_repeat)]
        per_window.append([ep["success"] for ep in reps])
        for i, ep in enumerate(reps):
            rows.append({"timesteps": timesteps, "slide": name,
                         "window": "%d %d %d" % tuple(w), "rep": i,
                         "success": int(ep["success"]), "steps": ep["steps"],
                         "return": round(ep["return"], 6),
                         "tiles_viewed": ep["tiles_viewed"],
                         "tiles_stepped": ep["tiles_stepped"],
                         "tiles_observed": ep["tiles_observed"],
                         "partial": round(ep["partial"], 6),
                         "seconds": ep["seconds"],
                         "policy_seconds": ep["policy_seconds"],
                         "env_seconds": ep["env_seconds"],
                         "actions": ep["actions"], "positions": ep["positions"],
                         "rewards": ep["rewards"], "overlaps": ep["overlaps"],
                         "shapings": ep["shapings"], "phis": ep["phis"]})
    return rows, per_window


def summarize(rows, per_window, n_repeat, max_step=None):
    """-> dict：success_rate / mean_reward / mean_ep_length / tiles_viewed_mean /
    n_episodes（+ success_at_<n>，n_repeat > 1 时）。
    v0.3.2：+ tiles_stepped_mean / tiles_observed_mean / partial / success@N /
    pass^<n>（n_repeat > 1）/ latency_step_ms / latency_ep_s（rows 有 seconds 时）。
    `success_at_<n>`（同窗口 n 条至少一条成功）与 `success@N`（前 N 步内成功）不是一回事。"""
    succ = np.array([r["success"] for r in rows], dtype=float)
    steps = np.array([r["steps"] for r in rows], dtype=float)
    out = {"success_rate": float(succ.mean()),
           "mean_reward": float(np.mean([r["return"] for r in rows])),
           "mean_ep_length": float(steps.mean()),
           "tiles_viewed_mean": float(np.mean([r["tiles_viewed"] for r in rows])),
           "n_episodes": len(rows)}
    if n_repeat > 1:
        out[f"success_at_{n_repeat}"] = float(np.mean([any(s) for s in per_window]))
    if rows and "tiles_observed" in rows[0]:
        out["tiles_stepped_mean"] = float(np.mean([r["tiles_stepped"] for r in rows]))
        out["tiles_observed_mean"] = float(np.mean([r["tiles_observed"] for r in rows]))
    if rows and "partial" in rows[0]:
        out["partial"] = float(np.mean([r["partial"] for r in rows]))
    for n in SUCCESS_AT_STEPS:
        if max_step is not None and max_step < n:
            out[f"success@{n}"] = float("nan")
        else:
            out[f"success@{n}"] = float(np.mean(succ * (steps <= n)))
    if n_repeat > 1:
        out[f"pass^{n_repeat}"] = float(np.mean([all(s) for s in per_window]))
    if rows and "seconds" in rows[0]:
        sec = np.array([r["seconds"] for r in rows], dtype=float)
        out["latency_step_ms"] = float(sec.sum() / max(steps.sum(), 1) * 1000.0)
        out["latency_ep_s"] = float(sec.mean())
    return out
