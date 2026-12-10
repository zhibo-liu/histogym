"""v0.3.7（任务书 31）：llm 策略——不联网。解析 / 提示词是纯函数；整条 episode 用假客户端
（脚本化回复）在 minicamelyon16 的单 slide 上跑。"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from histogym.policies import llm_policy as lp  # noqa: E402

IMG = "data/minicamelyon16/tumor_001.tif"
XML = "data/minicamelyon16/tumor_001.xml"
needs_slide = pytest.mark.skipif(not (os.path.exists(IMG) and os.path.exists(XML)),
                                 reason="minicamelyon16 data not available")


def test_static_block_is_long_enough_and_complete():
    """31 §6.2：静态指令块 ≥ 1,100 token（这里按 ≥ 1,000 个英文词粗估，实测 1.3 token / 词）。"""
    for prompt in ("navigate-7", "navigate-7-react", "navigate-1"):
        for iface in ("step", "jump"):
            for layout in ("separate", "montage"):
                s = lp.build_static(prompt, iface, lp.prompt_layout(prompt, layout))
                assert "{{" not in s and len(s.split()) >= 1000
                assert ("goto" in s) == (iface == "jump")
                assert ("Observation:" in s) == prompt.endswith("react")
    assert lp.build_static() == lp.build_static()          # 逐字相同才有前缀缓存


def test_parse_step():
    assert lp.parse_step('{"action": "ZOOM_IN", "why": "pale area"}') == (4, "pale area")
    assert lp.parse_step('Observation: x\nReasoning: y\n{"action":"left","why":"z"}')[0] == 2
    assert lp.parse_step('```json\n{"action": "zoom out"}\n```')[0] == 5
    assert lp.parse_step("I cannot help with medical images.")[0] is None
    assert lp.parse_step('{"action": "FLY"}')[0] is None
    assert lp.looks_refused("I'm sorry, I cannot assist with that")


class _Win:
    """parse_jump 只用到的几样：窗口 (z_s, x0, y0)、z_target、每层的窗口范围。"""
    def __init__(self, z_s=10, x0=3, y0=1, L=4):
        self.window, self.z_target = (z_s, x0, y0), z_s + L - 1

    def _window_range(self, z, frac=False):
        s = 2 ** (z - self.window[0])
        return (self.window[1] * s, (self.window[1] + 1) * s - 1,
                self.window[2] * s, (self.window[2] + 1) * s - 1)


def test_parse_jump_goto_and_box():
    env = _Win()
    assert lp.parse_jump('{"goto": {"z": 1, "x": 0, "y": 0}}', env)[0] == (10, 3, 1)
    assert lp.parse_jump('{"goto": {"z": 3, "x": 2, "y": 1}, "why": "w"}', env)[0] == (12, 14, 5)
    assert lp.parse_jump('{"goto": {"z": 3, "x": 4, "y": 0}}', env)[2] == "out_of_window"
    assert lp.parse_jump('{"goto": {"z": 5, "x": 0, "y": 0}}', env)[2] == "out_of_window"
    assert lp.parse_jump("nonsense", env)[2] == "unparsable"
    # 缩略图 512 px：128 px 的框 = 第 3 层（4×4 格），中心 (320, 64) → 格 (2, 0)
    assert lp.parse_jump('{"box": [256, 0, 384, 128]}', env)[0] == (12, 14, 4)
    # 整张缩略图 = 根 tile；极小的框夹到目标层
    assert lp.parse_jump('{"box": [0, 0, 512, 512]}', env)[0] == (10, 3, 1)
    assert lp.parse_jump('{"box": [510, 510, 511, 511]}', env)[0] == (13, 31, 15)
    assert lp.parse_jump('{"box": [600, 0, 700, 100]}', env)[2] == "out_of_window"


class _FakeClient:
    provider, model = "fake", "fake-1"

    def __init__(self, replies):
        self.replies, self.keys, self.n_images = list(replies), [], []

    def usd(self, tin=None, tout=None):
        return 0.0

    def ask(self, key, static, images, text, temperature=0.0, max_tokens=120):
        self.keys.append(key)
        self.n_images.append(len(images))
        assert all(png[:4] == b"\x89PNG" for _, png in images)
        r = self.replies.pop(0) if self.replies else '{"action": "STAY"}'
        return {"text": r, "in": 100, "cached": 60, "out": 10, "lat": 0.01, "hit": False}


def _env(max_step=6):
    from histogym.envs.histo_env import HistoEnv
    return HistoEnv(img_path=IMG, xml_path=XML, tile_size=256, result_path="/tmp",
                    levels=3, target_offset=1, max_step=max_step, obs_size=64, verbose=0)


@needs_slide
def test_step_episode_counts_and_illegal_reply():
    env = _env()
    w = env._default_window() if env.levels is None else (env._z_s(), 0, 0)
    client = _FakeClient(['{"action": "ZOOM_IN", "why": "a"}', "no json here", "still none",
                          '{"action": "RIGHT", "why": "b"}'])
    out = lp.LLMPolicy(client, "step", "navigate-7", "separate").run(env, w)
    assert out["actions"][:3] == [4, 6, 3]          # 非法回复重试一次仍非法 → STAY
    assert out["n_illegal"] == 1 and out["n_calls"] == len(client.keys)
    assert out["steps"] == len(out["actions"]) <= 6
    assert set(client.n_images) == {3}
    assert out["tiles_observed"] >= out["tiles_stepped"]
    assert client.keys[2]["attempt"] == 1 and client.keys[1]["attempt"] == 0
    assert client.keys[3]["actions"] == "46"         # 缓存键里是已执行的动作序列
    env.close()


@needs_slide
def test_jump_walks_shortest_path_and_montage_has_two_images():
    env = _env(max_step=8)
    w = (env._z_s(), 0, 0)
    client = _FakeClient(['{"goto": {"z": 3, "x": 1, "y": 1}, "why": "a"}',
                          '{"goto": {"z": 9, "x": 0, "y": 0}}', '{"goto": {"z": 9, "x": 0, "y": 0}}'])
    out = lp.LLMPolicy(client, "jump", "navigate-7", "montage").run(env, w)
    assert set(client.n_images) == {2}
    assert out["queries"][0]["plan_len"] >= 2        # 两次 ZOOM_IN 起步
    z, x, y = lp.tile_of(out["positions"][out["queries"][0]["plan_len"]])
    if not out["success"] or out["steps"] > out["queries"][0]["plan_len"]:
        assert (z - w[0] + 1, x, y) == (3, 1, 1)
        assert out["n_illegal_jump"] >= 1            # 第二问：层号越界，重试仍越界 → STAY
    assert out["steps"] <= 8
    env.close()


def test_jump_retries_planner_with_larger_cap(monkeypatch):
    """跳转：plan_to_tile 在默认状态上限内搜不到路时放开上限重搜（2026-10-14 首轮评估里
    L_full = 10 的切片上合法目标被 20 万状态上限判成「到不了」）。"""
    calls = []

    def fake_plan(env, start, target, max_states=200_000, pad=2, time_limit=None):
        calls.append(max_states)
        return None if max_states <= 200_000 else [4]

    monkeypatch.setattr(lp, "plan_to_tile", fake_plan)

    class _E(_Win):
        max_step, levels, n_actions = 2, 4, 7
        agent_pos = [10, 3, 1]
        _visited, _observed = {(10, 3, 1)}, {(10, 3, 1)}

        def _slide_name(self):
            return "s"

        def observe_tiles(self, tiles):
            pass

    class _Drv:
        def __init__(self, env, window, slide=None):
            self.env, self.steps, self.done, self.success = env, 0, False, False
            self.ret, self.actions, self.info = 0.0, [], {}

        pos = property(lambda self: list(self.env.agent_pos))

        def step(self, a):
            self.steps += 1
            self.actions.append(a)
            self.info = {"pos": tuple(self.env.agent_pos), "overlap": 0.0}
            self.done = self.steps >= self.env.max_step

        def result(self, **kw):
            return dict({"steps": self.steps, "return": 0.0, "success": False,
                         "tiles_stepped": 1, "tiles_observed": 1}, **kw)

    monkeypatch.setattr(lp, "EpisodeDriver", _Drv)
    monkeypatch.setattr(lp, "build_images", lambda env, pos, layout, base=None:
                        ([], {a: None for a in lp.MOVES}, None))
    monkeypatch.setattr(lp, "thumb_tiles", lambda env: [])
    client = _FakeClient(['{"goto": {"z": 2, "x": 0, "y": 0}}'] * 2)
    out = lp.LLMPolicy(client, "jump", "navigate-7", "separate").run(_E(), (10, 3, 1))
    assert calls[:2] == [200_000, lp.PLAN_MAX_STATES]
    assert out["actions"][0] == 4 and out["n_plan_none"] == 0 and out["n_plan_retry"] >= 1


def test_token_cap_none_does_not_stop():
    """任务书 38-B：输入 token 上限取消（TOKEN_CAP_IN = None）后只看美元上限。"""
    assert lp.TOKEN_CAP_IN is None
    c = object.__new__(lp.VLMClient)            # 不走 __init__（不需要密钥）
    c.shared, c.price_in, c.price_out = None, 0.1, 0.4
    c.tot = {"calls": 0, "in": 10 ** 9, "cached": 0, "out": 0}
    c.cap_usd, c.token_cap = 1000.0, None
    assert c.over_budget() is None               # 10 亿输入 token = 100 美元 < 1000
    c.cap_usd = 50.0
    assert c.over_budget().startswith("USD")     # 美元上限照旧
    c.cap_usd, c.token_cap = None, 45_000_000
    assert c.over_budget().startswith("input tokens")   # 显式给 token_cap 时仍生效


# ---------------------------------------------------------------- 39-A：不可达目标重问 / 时限 / 记忆


@needs_slide
def test_plan_to_tile_time_limit():
    """39-A：time_limit 极小 → 超时返回 None；None（默认）→ 照常返回路径。"""
    from histogym.envs.histo_env import HistoEnv
    env = HistoEnv(img_path=IMG, xml_path=XML, tile_size=256, result_path="/tmp", levels=None,
                   target_offset=1, max_step=6, obs_size=64, verbose=0)
    env.reset()
    z = env.z_target
    x_lo, x_hi, y_lo, y_hi = env._window_range(z)
    t = (z, (x_lo + x_hi) // 2, (y_lo + y_hi) // 2)     # 从根到最深层：要扩展上千个状态
    assert lp.plan_to_tile(env, env.agent_pos, t, time_limit=1e-6) is None
    plan = lp.plan_to_tile(env, env.agent_pos, t)
    assert plan is not None and len(plan) > 0
    env.close()


def _mock_jump(monkeypatch, plan_fn, max_step=2):
    """跳转分支的最小桩：假 env / driver / 图像；plan_to_tile 换成 plan_fn。"""
    monkeypatch.setattr(lp, "plan_to_tile", plan_fn)

    class _E(_Win):
        levels, n_actions = 4, 7
        agent_pos = [10, 3, 1]
        _visited, _observed = {(10, 3, 1)}, {(10, 3, 1)}

        def _slide_name(self):
            return "s"

        def observe_tiles(self, tiles):
            pass

    _E.max_step = max_step

    class _Drv:
        def __init__(self, env, window, slide=None):
            self.env, self.steps, self.done, self.success = env, 0, False, False
            self.ret, self.actions, self.info = 0.0, [], {}

        pos = property(lambda self: list(self.env.agent_pos))

        def step(self, a):
            self.steps += 1
            self.actions.append(a)
            self.info = {"pos": tuple(self.env.agent_pos), "overlap": 0.0}
            self.done = self.steps >= self.env.max_step

        def result(self, **kw):
            return dict({"steps": self.steps, "return": 0.0, "success": False,
                         "tiles_stepped": 1, "tiles_observed": 1}, **kw)

    monkeypatch.setattr(lp, "EpisodeDriver", _Drv)
    monkeypatch.setattr(lp, "build_images", lambda env, pos, layout, base=None:
                        ([], {a: None for a in lp.MOVES}, None))
    monkeypatch.setattr(lp, "thumb_tiles", lambda env: [])
    return _E()


BAD = '{"goto": {"z": 2, "x": 1, "y": 1}}'      # 桩里「不可达」的目标 = (11, 7, 3)
GOOD = '{"goto": {"z": 2, "x": 0, "y": 0}}'     # 可达 = (11, 6, 2)


def _plan_fn(calls):
    def f(env, start, target, max_states=200_000, pad=2, time_limit=None):
        calls.append((tuple(target), max_states, time_limit))
        return None if tuple(target) == (11, 7, 3) else [4]
    return f


def test_jump_unreachable_reasks_then_walks(monkeypatch):
    """39-A（O1）：第一次回不可达 tile、重问回可达 tile → 执行第二个目标的路径，n_plan_none = 0。"""
    calls = []
    env = _mock_jump(monkeypatch, _plan_fn(calls), max_step=1)
    client = _FakeClient([BAD, GOOD])
    out = lp.LLMPolicy(client, "jump", "navigate-7", "separate").run(env, (10, 3, 1))
    assert out["actions"] == [4] and out["n_plan_none"] == 0 and out["n_illegal_jump"] == 0
    q = out["queries"][0]
    assert q["retry_reply"] == GOOD and q["target0"] == [11, 7, 3] and q["plan_len"] == 1
    assert client.keys[1]["attempt"] == 1
    assert all(tl == lp.PLAN_TIME_LIMIT for _, _, tl in calls)
    assert out["n_plan_self"] == 0


def test_jump_unreachable_twice_stays(monkeypatch):
    """39-A：两次都不可达 → STAY，n_plan_none = 1、n_illegal_jump = 1。"""
    calls = []
    env = _mock_jump(monkeypatch, _plan_fn(calls), max_step=1)
    client = _FakeClient([BAD, BAD])
    out = lp.LLMPolicy(client, "jump", "navigate-7", "separate").run(env, (10, 3, 1))
    assert out["actions"] == [lp.STAY]
    assert out["n_plan_none"] == 1 and out["n_illegal_jump"] == 1 and out["n_calls"] == 2


def test_jump_failed_target_memory(monkeypatch):
    """39-A：同一 episode 内同一 (pos, 不可达目标) 第二次提交不再调用 plan_to_tile。"""
    calls = []
    env = _mock_jump(monkeypatch, _plan_fn(calls), max_step=2)
    client = _FakeClient([BAD, BAD, BAD, BAD])
    out = lp.LLMPolicy(client, "jump", "navigate-7", "separate").run(env, (10, 3, 1))
    assert out["actions"] == [lp.STAY, lp.STAY] and out["n_plan_none"] == 2
    bad = [c for c in calls if c[0] == (11, 7, 3)]
    assert len(bad) == 2                       # 只有第一次提交时搜了两轮（默认上限 + 放开）
    assert [c[1] for c in bad] == [200_000, lp.PLAN_MAX_STATES]


def test_jump_plan_self_counted(monkeypatch):
    """39-A：目标 = 当前 tile（plan == []）→ 原地跳，n_plan_self + 1，耗一步 STAY。"""
    monkeypatch.setattr(lp, "plan_to_tile", None)
    env = _mock_jump(monkeypatch, lambda *a, **k: [], max_step=1)
    client = _FakeClient(['{"goto": {"z": 1, "x": 0, "y": 0}}'])
    out = lp.LLMPolicy(client, "jump", "navigate-7", "separate").run(env, (10, 3, 1))
    assert out["actions"] == [lp.STAY] and out["n_plan_self"] == 1 and out["n_plan_none"] == 0


def test_run_vlm_fix_header(tmp_path):
    """39-A（O12）：旧表头少列 → 备份 .bak、按 COLUMNS 重写表头、旧行补空；表头一致 → 不动。"""
    import csv
    import run_vlm
    p = tmp_path / "x-episodes.csv"
    old = run_vlm.COLUMNS[:-2]
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(old)
        w.writerow([str(i) for i in range(len(old))])
    assert run_vlm.fix_header(str(p)) is True
    assert (tmp_path / "x-episodes.csv.bak").exists()
    rows = list(csv.DictReader(open(p, newline="")))
    assert list(rows[0].keys()) == run_vlm.COLUMNS
    assert rows[0][old[-1]] == str(len(old) - 1) and rows[0][run_vlm.COLUMNS[-1]] == ""
    assert run_vlm.fix_header(str(p)) is False
