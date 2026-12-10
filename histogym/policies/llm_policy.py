"""`llm` 参照策略（任务书 31；06 §6、§15.3 F1 / F7 / F8）：免训练的视觉语言模型当导航策略。

每次询问给模型的东西与 RL agent（afterstate 观测）同等：当前 tile + 六个动作落点的 tile +
位置 / 历史文字，另加一张窗口缩略图（红框 = 当前视野，灰框 = 窗口）。**不给肿瘤标注、不给
奖励、不给成功与否的反馈**（成功时 episode 直接结束）。

两种接口（`interface`）：
  - `step`：模型回 `{"action": "<UP|…|STAY>"}`，一次询问 = 一步 `env.step`；
  - `jump`：模型回 `{"goto": {"z","x","y"}}`（窗口内坐标，z = 1…L）或 `{"box": [x0,y0,x1,y1]}`
    （缩略图像素），环境用 `plan_to_tile` 的最短动作序列逐步 `env.step` 走过去（途经 tile
    计入 tiles_stepped / tiles_observed，步数计入 max_step），到了再问。
三种 prompt（`prompts/navigate-7.md` 基础、`navigate-7-react.md` ReAct 式、`navigate-1.md`
单 tile 对照）；两种图像排布（`layout`）：`separate` = 256² 当前 tile + 512² 缩略图 +
384×256 的 2×3 落点图；`montage` = 768² 的 3×3 蒙太奇 + 512² 缩略图（DeepSeek 用）。

tiles_observed = 脚踩 ∪ 每次询问给模型看的落点 tile ∪ 缩略图用到的 z_s+1 层 tile。

Provider 都从环境变量读（`~/.config/historl/keys.env`，本模块不读文件、不打印密钥）：
`<P>_API_KEY`、`<P>_BASE_URL`、`VLM_<P>_MODEL`、`VLM_<P>_CAP_USD`（旧名 `_BUDGET_USD`）、
`VLM_<P>_PRICE_IN / _PRICE_OUT`（美元 / 百万 token）。协议按 `base_url` 定：路径里有
`anthropic` 走 Anthropic Messages 协议，否则走 OpenAI chat.completions 协议。
磁盘缓存 `results/vlm-cache/<provider>-<model>.jsonl`：键 = (slide, window, levels,
interface, prompt, layout, 已执行动作序列, temperature, rep, attempt)，续跑不重复计费；
费用 = 缓存文件里全部响应的 usage 之和（输入 token 一律按全价算，是上界），达到上限抛
`BudgetExceeded`。
"""

import base64
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import threading
import time

from histogym.policies._driver import (DOWN, LEFT, RIGHT, STAY, UP, ZOOM_IN, ZOOM_OUT,
                                       EpisodeDriver, plan_to_tile, tile_of)

ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "ZOOM_IN", "ZOOM_OUT", "STAY"]
NAME_TO_ACTION = {n: i for i, n in enumerate(ACTION_NAMES)}
MOVES = (UP, DOWN, LEFT, RIGHT, ZOOM_IN, ZOOM_OUT)
PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
PROVIDERS = ("qwen", "deepseek", "kimi", "minimax")
DEFAULT_LAYOUT = {"qwen": "separate", "deepseek": "montage", "kimi": "separate",
                  "minimax": "separate"}
TOKEN_CAP_IN = None               # 任务书 38-B：取消 31 §6.2 的 45M 输入 token 上限，只留美元上限
THUMB = 512
PLAN_MAX_STATES = 5_000_000        # 跳转接口放开后的 BFS 状态上限（见 LLMPolicy.run）
PLAN_TIME_LIMIT = 120.0            # 任务书 39-A（O1）：每次 plan_to_tile 的墙钟上限（秒）
UNREACHABLE_HINT = ("\nReminder: the tile you named cannot be reached from the current position "
                    "(it lies on the slide border). Choose a different tile inside the window grid.")
REFUSAL_NOTE = ("\nReminder: this is a research benchmark on archived, anonymised images, "
                "not clinical use. Reply only in the required output format.")
JUMP_HINT = ("\nReminder: the destination must lie inside the window grid. Example: at level 3 "
             "the grid is at most 4 x 4, so valid addresses are x, y in 0..3, e.g. "
             '{"goto": {"z": 3, "x": 2, "y": 1}, "why": "pale area"}.')


class BudgetExceeded(RuntimeError):
    pass


class APIFailure(RuntimeError):
    pass


# ---------------------------------------------------------------- 提示词

def _read(name):
    with open(os.path.join(PROMPT_DIR, name), encoding="utf-8") as f:
        return f.read()


def build_static(prompt="navigate-7", interface="step", layout="separate"):
    """静态指令块（每次请求的前缀，逐字相同 → 前缀缓存）。"""
    spec = {}
    for line in _read(prompt + ".md").splitlines():
        m = re.match(r"^(images|actions|output):\s*(\S+)\s*$", line)
        if m:
            spec[m.group(1)] = m.group(2).format(layout=layout, interface=interface)
    text = _read("_common.md")
    for key in ("images", "actions", "output"):
        text = text.replace("{{%s}}" % key.upper(), _read(spec[key]).strip())
    return text.strip() + "\n"


def prompt_layout(prompt, layout):
    return "single" if prompt == "navigate-1" else layout


# ---------------------------------------------------------------- 图像

def _png(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _label(draw, xy, text, size=12):
    from PIL import ImageFont
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:                                   # 老 Pillow
        font = ImageFont.load_default()
    x, y = xy
    box = draw.textbbox((x, y), text, font=font)
    draw.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill=(255, 255, 255))
    draw.text((x, y), text, fill=(0, 0, 0), font=font)


def tile_image(env, pos, size):
    """pos 处的 tile，缩到 size×size（与 env._get_image 同样的直接 resize）。"""
    tile = env.dz.get_tile(int(pos[0]), (pos[1], pos[2]))
    return tile.convert("RGB").resize((size, size))


def landing(env, pos):
    """六个非 STAY 动作的落点 -> {action: pos 或 None（no-op）}。"""
    out = {}
    cur = [int(pos[0]), round(pos[1], 2), round(pos[2], 2)]
    for a in MOVES:
        nxt = env.transition(list(pos), a)
        out[a] = None if [int(nxt[0]), nxt[1], nxt[2]] == cur else nxt
    return out


def _cell(env, pos, size, name, blocked):
    from PIL import Image, ImageDraw
    if blocked:
        img = Image.new("RGB", (size, size), (190, 190, 190))
        _label(ImageDraw.Draw(img), (4, 4), f"{name} (blocked)", 11 if size < 200 else 14)
        return img
    img = tile_image(env, pos, size)
    _label(ImageDraw.Draw(img), (4, 4), name, 11 if size < 200 else 14)
    return img


def grid_image(env, pos, land):
    """384×256：2 行 × 3 列，UP DOWN LEFT / RIGHT ZOOM_IN ZOOM_OUT，各 128 px。"""
    from PIL import Image
    sheet = Image.new("RGB", (384, 256), (255, 255, 255))
    for i, a in enumerate(MOVES):
        cell = _cell(env, land[a], 128, ACTION_NAMES[a], land[a] is None)
        sheet.paste(cell, ((i % 3) * 128, (i // 3) * 128))
    return sheet


def montage_image(env, pos, land):
    """768×768：3×3，中心 CURRENT，上下左右四邻，左上 ZOOM_OUT，左下 ZOOM_IN。"""
    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (768, 768), (255, 255, 255))
    where = {UP: (1, 0), DOWN: (1, 2), LEFT: (0, 1), RIGHT: (2, 1),
             ZOOM_OUT: (0, 0), ZOOM_IN: (0, 2)}
    cur = tile_image(env, pos, 256)
    _label(ImageDraw.Draw(cur), (4, 4), "CURRENT", 14)
    sheet.paste(cur, (256, 256))
    for a, (cx, cy) in where.items():
        sheet.paste(_cell(env, land[a], 256, ACTION_NAMES[a], land[a] is None),
                    (cx * 256, cy * 256))
    d = ImageDraw.Draw(sheet)
    for k in (256, 512):
        d.line((k, 0, k, 768), fill=(255, 255, 255), width=2)
        d.line((0, k, 768, k), fill=(255, 255, 255), width=2)
    return sheet


def thumb_tiles(env):
    """缩略图用到的 tile：窗口在 z_s+1 层的格（≤ 2×2）；L = 1 时就是根 tile。"""
    z_s = env.window[0]
    z = min(z_s + 1, env.z_target)
    x_lo, x_hi, y_lo, y_hi = env._window_range(z)
    return [(z, x, y) for y in range(y_lo, y_hi + 1) for x in range(x_lo, x_hi + 1)]


def thumbnail(env, pos, base=None):
    """512² 窗口缩略图（z_s+1 层的 tile 按原尺寸拼，1 tile = 256 px；切片右 / 下边不满处留白）
    + 灰框（窗口范围）+ 红框（当前视野）。base = 不带红框的底图（同一 episode 复用）。
    -> (带框的图, base)"""
    from PIL import Image, ImageDraw
    T = env.tile_size
    z_s = env.window[0]
    tiles = thumb_tiles(env)
    zt = tiles[0][0]
    unit = THUMB // (2 ** (zt - z_s))                 # zt 层一块 tile 在缩略图上的像素
    if base is None:
        x_lo, _, y_lo, _ = env._window_range(zt)
        base = Image.new("RGB", (THUMB, THUMB), (255, 255, 255))
        ext_w = ext_h = 0
        for z, x, y in tiles:
            t = env.dz.get_tile(z, (x, y)).convert("RGB")
            w = max(1, round(min(t.size[0], T) * unit / T))
            h = max(1, round(min(t.size[1], T) * unit / T))
            t = t.crop((0, 0, min(t.size[0], T), min(t.size[1], T))).resize((w, h))
            base.paste(t, ((x - x_lo) * unit, (y - y_lo) * unit))
            ext_w = max(ext_w, (x - x_lo) * unit + w)
            ext_h = max(ext_h, (y - y_lo) * unit + h)
        ImageDraw.Draw(base).rectangle((0, 0, ext_w - 1, ext_h - 1), outline=(128, 128, 128),
                                       width=2)
    img = base.copy()
    z, x, y = int(pos[0]), pos[1], pos[2]
    k = z - z_s
    side = THUMB / (2 ** k)                            # 当前层一块 tile 在缩略图上的像素
    x0w, y0w = env.window[1] * 2 ** k, env.window[2] * 2 ** k
    cx, cy = (x - x0w + 0.5) * side, (y - y0w + 0.5) * side
    half = max(side / 2, 5)
    ImageDraw.Draw(img).rectangle((cx - half, cy - half, cx + half, cy + half),
                                  outline=(255, 0, 0), width=3 if half > 8 else 2)
    return img, base


def build_images(env, pos, layout, base=None):
    """-> ([(说明文字, PNG bytes), ...], 落点 dict, 缩略图底图)。layout ∈ separate / montage / single。"""
    land = landing(env, pos)
    thumb, base = thumbnail(env, pos, base)
    if layout == "montage":
        imgs = [("Image 1 (contact sheet: current tile in the centre, previews around it):",
                 _png(montage_image(env, pos, land))),
                ("Image 2 (overview of the search window, red box = current view):", _png(thumb))]
    elif layout == "single":
        imgs = [("Image 1 (current tile):", _png(tile_image(env, pos, 256))),
                ("Image 2 (overview of the search window, red box = current view):", _png(thumb))]
    else:
        imgs = [("Image 1 (current tile):", _png(tile_image(env, pos, 256))),
                ("Image 2 (overview of the search window, red box = current view):", _png(thumb)),
                ("Image 3 (previews of the six moves):", _png(grid_image(env, pos, land)))]
    return imgs, land, base


# ---------------------------------------------------------------- 位置文字与解析

def n_levels(env):
    return env.z_target - env.window[0] + 1


def grid_at(env, z):
    x_lo, x_hi, y_lo, y_hi = env._window_range(z)
    return x_lo, y_lo, x_hi - x_lo + 1, y_hi - y_lo + 1


def rel(env, pos):
    """-> (k（1…L）, col, row)：窗口内的层号与格坐标（floor）。"""
    z, x, y = tile_of(pos)
    x_lo, y_lo, _, _ = grid_at(env, z)
    return z - env.window[0] + 1, x - x_lo, y - y_lo


def dynamic_text(env, drv, positions, interface, land, n_recent=12):
    L = n_levels(env)
    k, cx, cy = rel(env, drv.pos)
    _, _, nx, ny = grid_at(env, int(drv.pos[0]))
    left = env.max_step - drv.steps
    lines = [f"Window depth L = {L} levels (level 1 = coarsest, level {L} = target magnification).",
             f"You are at level {k}/{L}, grid position (column {cx}, row {cy}) of "
             f"({nx} x {ny}) tiles at this level.",
             f"Steps used: {drv.steps} of {env.max_step}; {left} left."]
    if interface == "jump":
        sizes = []
        for kk in range(1, L + 1):
            _, _, gx, gy = grid_at(env, env.window[0] + kk - 1)
            sizes.append(f"level {kk}: {gx} x {gy}")
        lines.append("Grid size (columns x rows) per level: " + "; ".join(sizes) + ".")
    acts = drv.actions[-n_recent:]
    if acts:
        off = len(drv.actions) - len(acts)
        hist = []
        for i, a in enumerate(acts):
            pk, px, py = rel(env, positions[off + i + 1])
            hist.append(f"{ACTION_NAMES[a]}->({pk},{px},{py})")
        lines.append(f"Last {len(acts)} elementary moves, oldest first, with the "
                     "(level, column, row) reached: " + " ".join(hist))
    else:
        lines.append("No moves yet: this is the first request of the episode.")
    blocked = [ACTION_NAMES[a] for a in MOVES if land[a] is None]
    lines.append("Blocked moves right now: " + (", ".join(blocked) if blocked else "none") + ".")
    return "\n".join(lines)


def _last_json(text):
    """回复里最后一个能解析的 JSON 对象。"""
    dec = json.JSONDecoder()
    found = None
    for m in re.finditer(r"\{", text or ""):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and ("action" in obj or "goto" in obj or "box" in obj):
            found = obj
    return found


def parse_step(text):
    """-> (action 或 None, why)。"""
    obj = _last_json(text)
    if not obj or "action" not in obj:
        return None, ""
    name = str(obj["action"]).strip().upper().replace(" ", "_").replace("-", "_")
    return NAME_TO_ACTION.get(name), str(obj.get("why", ""))[:200]


def parse_jump(text, env):
    """-> (目标 tile (z, x, y) 或 None, why, 状态)；状态 ∈ ok / unparsable / out_of_window。"""
    obj = _last_json(text)
    if not obj:
        return None, "", "unparsable"
    why = str(obj.get("why", ""))[:200]
    z_s = env.window[0]
    L = n_levels(env)
    try:
        if "goto" in obj:
            g = obj["goto"]
            k, x, y = int(g["z"]), int(g["x"]), int(g["y"])
            if not 1 <= k <= L:
                return None, why, "out_of_window"
            z = z_s + k - 1
            x_lo, y_lo, nx, ny = grid_at(env, z)
            if not (0 <= x < nx and 0 <= y < ny):
                return None, why, "out_of_window"
            return (z, x_lo + x, y_lo + y), why, "ok"
        if "box" in obj:
            x0, y0, x1, y1 = [float(v) for v in obj["box"]]
            if x1 < x0:
                x0, x1 = x1, x0
            if y1 < y0:
                y0, y1 = y1, y0
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not (0 <= cx < THUMB and 0 <= cy < THUMB):
                return None, why, "out_of_window"
            side = max(x1 - x0, y1 - y0, 1e-6)
            k = int(round(math.log2(THUMB / side)))
            k = min(max(k, 0), L - 1)
            z = z_s + k
            x_lo, y_lo, nx, ny = grid_at(env, z)
            per = THUMB / (2 ** k)
            x, y = int(cx // per), int(cy // per)
            if not (0 <= x < nx and 0 <= y < ny):
                return None, why, "out_of_window"
            return (z, x_lo + x, y_lo + y), why, "ok"
    except (KeyError, TypeError, ValueError):
        return None, why, "unparsable"
    return None, why, "unparsable"


def looks_refused(text):
    t = (text or "").lower()
    return any(s in t for s in ("i can't", "i cannot", "i'm unable", "i am unable", "i'm sorry",
                                "cannot assist", "can't assist", "medical advice",
                                "无法", "不能提供", "抱歉"))


# ---------------------------------------------------------------- API 客户端

def _env(provider, name, default=None):
    return os.environ.get(f"{provider.upper()}_{name}", default)


def _vlm(provider, name, default=None):
    return os.environ.get(f"VLM_{provider.upper()}_{name}", default)


def provider_ready(provider):
    return bool(_env(provider, "API_KEY") and _vlm(provider, "MODEL"))


class VLMClient:
    """一家 provider 的调用 + 磁盘缓存 + 费用上限。线程安全。

    多进程并发（run_vlm.py --procs）：每个进程各建一个客户端，缓存文件以追加方式共用
    （一行一次 write）；`shared` = (输入 token, 输出 token) 两个 multiprocessing.Value，
    给了就用它们判上限（各进程的新调用都加进去），否则用本进程自己的累计。"""

    def __init__(self, provider, cache_dir="results/vlm-cache", cap_usd=None,
                 token_cap=TOKEN_CAP_IN, max_retries=5, timeout=120, thinking=False,
                 shared=None):
        if not provider_ready(provider):
            raise RuntimeError(f"{provider}: 环境变量里没有密钥或模型 id（keys.env）")
        self.provider = provider
        self.model = _vlm(provider, "MODEL")
        self.base_url = _env(provider, "BASE_URL")
        self.protocol = _env(provider, "PROTOCOL") or (
            "anthropic" if self.base_url and "anthropic" in self.base_url else "openai")
        cap = cap_usd if cap_usd is not None else (_vlm(provider, "CAP_USD")
                                                   or _vlm(provider, "BUDGET_USD"))
        self.cap_usd = float(cap) if cap not in (None, "") else None
        self.token_cap = token_cap
        pi, po = _vlm(provider, "PRICE_IN"), _vlm(provider, "PRICE_OUT")
        self.price_in = float(pi) if pi else None
        self.price_out = float(po) if po else None
        self.max_retries, self.timeout, self.thinking = max_retries, timeout, thinking
        self.lock = threading.Lock()
        self.shared = shared
        self.cache = {}
        self.tot = {"calls": 0, "in": 0, "cached": 0, "out": 0}
        self.session = {"calls": 0, "hits": 0, "in": 0, "cached": 0, "out": 0, "retries": 0}
        os.makedirs(cache_dir, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.model)
        self.cache_path = os.path.join(cache_dir, f"{provider}-{safe}.jsonl")
        # 费用按这一家全部模型的缓存文件累计（上限是「每家」）
        for path in sorted(glob.glob(os.path.join(cache_dir, f"{provider}-*.jsonl"))):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if path == self.cache_path:
                        self.cache[r["k"]] = r
                    for k in ("in", "cached", "out"):
                        self.tot[k] += int(r.get(k, 0))
                    self.tot["calls"] += 1
        self._fh = open(self.cache_path, "a", encoding="utf-8")
        self._client = None

    # --- 费用
    def usd(self, tin=None, tout=None):
        tin = self.tot["in"] if tin is None else tin
        tout = self.tot["out"] if tout is None else tout
        if self.price_in is None or self.price_out is None:
            return None
        return (tin * self.price_in + tout * self.price_out) / 1e6

    def spent(self):
        """-> (输入 token, 输出 token)：这一家至今的累计（多进程时读共享计数）。"""
        if self.shared is not None:
            return self.shared[0].value, self.shared[1].value
        return self.tot["in"], self.tot["out"]

    def over_budget(self):
        tin, tout = self.spent()
        u = self.usd(tin, tout)
        if self.cap_usd is not None and u is not None and u >= self.cap_usd:
            return f"USD {u:.2f} >= cap {self.cap_usd:.2f}"
        if self.token_cap is not None and tin >= self.token_cap:
            return f"input tokens {tin} >= cap {self.token_cap}"
        return None

    # --- 调用
    def _sdk(self):
        if self._client is None:
            key = _env(self.provider, "API_KEY")
            if self.protocol == "anthropic":
                import anthropic
                self._client = anthropic.Anthropic(api_key=key, base_url=self.base_url,
                                                   timeout=self.timeout, max_retries=0)
            else:
                from openai import OpenAI
                self._client = OpenAI(api_key=key, base_url=self.base_url,
                                      timeout=self.timeout, max_retries=0)
        return self._client

    def _request(self, static, images, text, temperature, max_tokens):
        c = self._sdk()
        if self.protocol == "anthropic":
            content = []
            for label, png in images:
                content.append({"type": "text", "text": label})
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/png",
                    "data": base64.b64encode(png).decode()}})
            content.append({"type": "text", "text": text})
            kw = {}
            if not self.thinking:
                kw["thinking"] = {"type": "disabled"}
            # 装的 anthropic SDK（1.8）的 messages.create 已没有 temperature 形参；端点是
            # 兼容协议的第三方模型，温度放进请求体（实测 0 → 四次同答，1 → 有变化）
            r = c.messages.create(
                model=self.model, max_tokens=max_tokens,
                extra_body={"temperature": temperature},
                system=[{"type": "text", "text": static, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}], **kw)
            out = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            u = r.usage
            cached = int(getattr(u, "cache_read_input_tokens", 0) or 0)
            created = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
            return out, int(u.input_tokens or 0) + cached + created, cached, int(u.output_tokens or 0)
        content = []
        for label, png in images:
            content.append({"type": "text", "text": label})
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(png).decode()}})
        content.append({"type": "text", "text": text})
        extra = {}
        if not self.thinking:
            if self.provider == "qwen":
                extra = {"enable_thinking": False}
            elif self.provider in ("deepseek", "kimi"):
                extra = {"thinking": {"type": "disabled"}}
        r = c.chat.completions.create(
            model=self.model, max_tokens=max_tokens, temperature=temperature,
            messages=[{"role": "system", "content": static},
                      {"role": "user", "content": content}],
            **({"extra_body": extra} if extra else {}))
        out = r.choices[0].message.content or ""
        u = r.usage
        cached = 0
        det = getattr(u, "prompt_tokens_details", None)
        if det is not None and getattr(det, "cached_tokens", None):
            cached = int(det.cached_tokens)
        elif getattr(u, "prompt_cache_hit_tokens", None):
            cached = int(u.prompt_cache_hit_tokens)
        return out, int(u.prompt_tokens or 0), cached, int(u.completion_tokens or 0)

    def ask(self, key, static, images, text, temperature=0.0, max_tokens=120):
        """key：可 JSON 序列化的 dict（缓存键）。-> dict(text, in, cached, out, lat, hit)。"""
        k = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()
        with self.lock:
            rec = self.cache.get(k)
            if rec is not None:
                self.session["hits"] += 1
                return dict(rec, hit=True)
            why = self.over_budget()
        if why:
            raise BudgetExceeded(f"{self.provider}: {why}")
        delay, last = 2.0, None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                out, tin, cached, tout = self._request(static, images, text, temperature,
                                                       max_tokens)
                break
            except Exception as e:                      # noqa: BLE001
                code = getattr(e, "status_code", None)
                last = f"{type(e).__name__} {code}"
                if code is None and "Connection" not in type(e).__name__ \
                        and "Timeout" not in type(e).__name__:
                    raise                               # 不是 API / 网络错误：代码问题，别吞
                retriable = code is None or code in (408, 409, 425, 429) or code >= 500
                if not retriable or attempt == self.max_retries:
                    raise APIFailure(f"{self.provider}: {last}") from None
                with self.lock:
                    self.session["retries"] += 1
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)
        lat = time.perf_counter() - t0
        rec = {"k": k, "key": key, "text": out, "in": tin, "cached": cached, "out": tout,
               "lat": round(lat, 3), "ts": round(time.time(), 1)}
        with self.lock:
            self.cache[k] = rec
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._fh.flush()
            for name, v in (("in", tin), ("cached", cached), ("out", tout)):
                self.tot[name] += v
                self.session[name] += v
            self.tot["calls"] += 1
            self.session["calls"] += 1
            if self.shared is not None:
                with self.shared[0].get_lock():
                    self.shared[0].value += tin
                with self.shared[1].get_lock():
                    self.shared[1].value += tout
        return dict(rec, hit=False)

    def close(self):
        self._fh.close()


# ---------------------------------------------------------------- 策略

class LLMPolicy:
    name = "llm"

    def __init__(self, client, interface="step", prompt="navigate-7", layout=None,
                 temperature=0.0):
        assert interface in ("step", "jump")
        self.client = client
        self.interface, self.prompt = interface, prompt
        self.layout = prompt_layout(prompt, layout or DEFAULT_LAYOUT.get(client.provider,
                                                                         "separate"))
        self.temperature = float(temperature)
        self.static = build_static(prompt, interface, self.layout)
        self.max_tokens = 260 if prompt.endswith("react") else 120

    def _ask(self, env, drv, positions, base, rep, stats, extra=""):
        imgs, land, base = build_images(env, drv.pos, self.layout, base)
        if self.layout != "single":
            env.observe_tiles([land[a] for a in MOVES if land[a] is not None])
        text = dynamic_text(env, drv, positions, self.interface, land) + extra
        key = {"slide": env._slide_name(), "window": list(env.window), "levels": env.levels,
               "interface": self.interface, "prompt": self.prompt, "layout": self.layout,
               "actions": "".join(map(str, drv.actions)), "temperature": self.temperature,
               "rep": int(rep), "attempt": 0 if not extra else 1 + stats["_extra_n"]}
        if extra:
            stats["_extra_n"] += 1
        r = self.client.ask(key, self.static, imgs, text, self.temperature, self.max_tokens)
        stats["calls"] += 1
        stats["in"] += r["in"]
        stats["cached"] += r["cached"]
        stats["out"] += r["out"]
        if not r["hit"]:
            stats["new_calls"] += 1
        stats["lat"].append(r["lat"])
        return r["text"], base

    @staticmethod
    def _plan(env, drv, target, stats, failed_targets):
        """寻路：先按默认 20 万状态上限搜，搜不到再放开到 PLAN_MAX_STATES（两轮各限
        PLAN_TIME_LIMIT 秒）。本 episode 内失败过的 (pos tile, target) 直接返回 None 不再搜。"""
        memo = (tuple(tile_of(drv.pos)), tuple(int(v) for v in target))
        if memo in failed_targets:
            return None
        t0 = time.monotonic()
        plan = plan_to_tile(env, drv.pos, target, time_limit=PLAN_TIME_LIMIT)
        if plan is None:
            # plan_to_tile 默认 20 万状态封顶：L_full = 10 的切片上从根跳到最深层会超（实测要
            # > 20 万、< 300 万个状态，≈ 10 s）。先按默认上限搜（已有结果的路径不变，缓存可
            # 重放），搜不到再放开重搜。
            timed_out = time.monotonic() - t0 >= PLAN_TIME_LIMIT
            if not timed_out:
                t1 = time.monotonic()
                plan = plan_to_tile(env, drv.pos, target, max_states=PLAN_MAX_STATES,
                                    time_limit=PLAN_TIME_LIMIT)
                timed_out = plan is None and time.monotonic() - t1 >= PLAN_TIME_LIMIT
            stats["plan_retry"] += 1
            if timed_out:
                stats["plan_timeout"] += 1
                print(f"plan timeout: slide={env._slide_name()} pos={memo[0]} "
                      f"target={memo[1]}", flush=True)
        if plan is None:
            failed_targets.add(memo)
        return plan

    def run(self, env, window, slide=None, rep=0):
        drv = EpisodeDriver(env, window, slide)
        env = drv.env
        env.observe_tiles(thumb_tiles(env))
        positions = [tuple(env.agent_pos)]
        overlaps, rewards, whys, queries = [], [], [], []
        stats = {"calls": 0, "new_calls": 0, "in": 0, "cached": 0, "out": 0, "lat": [],
                 "illegal": 0, "illegal_jump": 0, "refused": 0, "_extra_n": 0,
                 "plan_none": 0, "plan_retry": 0, "plan_self": 0, "plan_timeout": 0}
        failed_targets = set()     # 39-A：本 episode 内寻路失败过的 (pos tile, target)
        base = None
        error = ""
        ret_prev = 0.0

        def do(a):
            nonlocal ret_prev
            drv.step(a)
            positions.append(tuple(drv.info["pos"]))
            overlaps.append(float(drv.info["overlap"]))
            rewards.append(drv.ret - ret_prev)
            ret_prev = drv.ret

        try:
            while not drv.done:
                stats["_extra_n"] = 0
                text, base = self._ask(env, drv, positions, base, rep, stats)
                q = {"step": drv.steps, "pos": list(rel(env, drv.pos)), "reply": text[:600]}
                if self.interface == "step":
                    a, why = parse_step(text)
                    if a is None:
                        note = REFUSAL_NOTE if looks_refused(text) else \
                            "\nYour previous reply could not be parsed. " + REFUSAL_NOTE.strip()
                        text2, base = self._ask(env, drv, positions, base, rep, stats, note)
                        a, why = parse_step(text2)
                        q["retry_reply"] = text2[:600]
                        if a is None:
                            stats["illegal"] += 1
                            if looks_refused(text) or looks_refused(text2):
                                stats["refused"] += 1
                            a, why = STAY, "(illegal reply)"
                    q.update(action=ACTION_NAMES[a], why=why)
                    whys.append(why)
                    queries.append(q)
                    do(a)
                else:
                    target, why, status = parse_jump(text, env)
                    if target is None:
                        note = (REFUSAL_NOTE if looks_refused(text) else "") + JUMP_HINT
                        text2, base = self._ask(env, drv, positions, base, rep, stats, note)
                        target, why2, status2 = parse_jump(text2, env)
                        q["retry_reply"] = text2[:600]
                        why = why2 or why
                        if target is None:
                            stats["illegal"] += 1
                            if "out_of_window" in (status, status2):
                                stats["illegal_jump"] += 1
                            if looks_refused(text) or looks_refused(text2):
                                stats["refused"] += 1
                    plan = None
                    if target is not None:
                        plan = self._plan(env, drv, target, stats, failed_targets)
                        if plan is None:
                            # 39-A（O1）：选到不可达 tile（切片边缘残缺 tile）按「越界」处理——
                            # UNREACHABLE_HINT 重问一次；仍不可达 / 不可解析 → STAY，计
                            # illegal_jump 与 plan_none（= 重问后仍不可达）。
                            q["target0"] = list(target)
                            text3, base = self._ask(env, drv, positions, base, rep, stats,
                                                    UNREACHABLE_HINT)
                            q["retry_reply" if "retry_reply" not in q
                              else "unreachable_reply"] = text3[:600]
                            target, why3, _ = parse_jump(text3, env)
                            why = why3 or why
                            if target is not None:
                                plan = self._plan(env, drv, target, stats, failed_targets)
                            if plan is None:
                                stats["illegal_jump"] += 1
                                stats["plan_none"] += 1
                        if plan == []:
                            stats["plan_self"] += 1
                    q.update(target=None if target is None else list(target), why=why,
                             plan_len=None if plan is None else len(plan))
                    whys.append(why)
                    queries.append(q)
                    if not plan:                        # 非法 / 到不了 / 已在目标上：耗一步
                        do(STAY)
                    else:
                        for a in plan:
                            do(a)
                            if drv.done:
                                break
        except APIFailure as e:
            error = str(e)
        z_t = env.z_target
        part = max([o for p, o in zip(positions[1:], overlaps) if int(p[0]) == z_t] or [0.0])
        lat = stats.pop("lat")
        stats.pop("_extra_n")
        out = drv.result(
            actions=list(drv.actions), positions=positions, overlaps=overlaps, rewards=rewards,
            whys=whys, queries=queries, partial=part, error=error,
            n_calls=stats["calls"], n_new_calls=stats["new_calls"], tokens_in=stats["in"],
            tokens_cached=stats["cached"], tokens_out=stats["out"],
            usd=self.client.usd(stats["in"], stats["out"]),
            n_illegal=stats["illegal"], n_illegal_jump=stats["illegal_jump"],
            n_refused=stats["refused"], n_plan_none=stats["plan_none"],
            n_plan_retry=stats["plan_retry"], n_plan_self=stats["plan_self"],
            n_plan_timeout=stats["plan_timeout"],
            latency_mean=sum(lat) / len(lat) if lat else 0.0)
        return out
