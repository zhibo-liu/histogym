"""任务书 47：全部方法 × L2–L9 + full 的逐 episode 读取（只读已有记录）。

`episodes(method, L)` -> DataFrame(key, slide, window, label, success, tiles_observed, mode)，
mode 是该方法在表 II 里的口径（训练类 sto，VLM det，参照 ref）。方法名与 `ladder-all.csv` 一致。
记录缺失 -> FileNotFoundError（调用方记 NA 与原因）。
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark as B  # noqa: E402

WINDOWS = "splits/c16-eval-windows.csv"
TIERS = ["2", "3", "4", "5", "6", "7", "8", "9", "full"]
SEEDS3 = (0, 1, 2)
SEEDS5 = (0, 1, 2, 3, 4)
_c = {}


def _wt():
    if "wt" not in _c:
        _c["wt"] = B.load_windows(WINDOWS)
    return _c["wt"]


def label_map(L):
    w = _wt()
    w = w[w["L"] == L]
    return dict(zip(w["slide"] + "|" + w["window"], w["label"]))


def _tag(df, L, mode):
    df = df.copy()
    df["window"] = df["window"].astype(str)
    df["wkey"] = df["slide"] + "|" + df["window"]
    lm = label_map(L)
    df["label"] = df["wkey"].map(lm)
    if "tiles_observed" not in df:
        df["tiles_observed"] = df["tiles_viewed"]
    df = df[df["label"].notna()]       # 只留评估窗口表里的窗口
    df["mode"] = mode
    return df[["wkey", "slide", "window", "label", "success", "tiles_observed", "mode"]]


# ---- 训练类（runs/*-<name>/eval-final.csv，取 sto）----
def _tuned(L):
    return ("paper-B2-lr1e-4-n2048-e0-s{s}", SEEDS3) if L == "7" else (f"tuned-A-l{L}-s{{s}}", SEEDS3)


def _ppo(L):
    return {"2": ("gap-C-l2-s{s}", SEEDS3), "9": ("gap-C-l9-s{s}", SEEDS3),
            "4": ("abl-F-l4-s{s}", SEEDS5), "6": ("abl-F-l6-s{s}", SEEDS5), "8": ("abl-F-l8-s{s}", SEEDS5)
            }.get(L, (f"main-ppo-virchow2-l{L}-s{{s}}", SEEDS5))


def _ent(L):
    if L in ("6", "7", "full"):
        return f"gap-D-ent-l{L}-s{{s}}", SEEDS3
    return f"gap2-A-ent-l{L}-s{{s}}", SEEDS3


RL = {
    "ppo": _ppo, "ppo-ent0.01": _ent, "ppo-tuned": _tuned,
    "ppo-tuned-cls": lambda L: (f"cls-A-l{L}-s{{s}}", SEEDS3),
    "ppo-tuned-z4": lambda L: (f"close-C-z4-l{L}-s{{s}}", SEEDS3),
    "ppo-tuned-z4-cls": lambda L: (f"z4cls-A-l{L}-s{{s}}", SEEDS3),
    "dqn": lambda L: (f"main-dqn-virchow2-l{L}-s{{s}}", SEEDS3),
    "rppo": lambda L: (f"main-rppo-virchow2-l{L}-s{{s}}", SEEDS3),
    "qrdqn": lambda L: (f"main-qrdqn-gigapath-flash-l{L}-s{{s}}", SEEDS3),
}


def _rl(method, L):
    pat, seeds = RL[method](L)
    fr = []
    for s in seeds:
        name = pat.format(s=s)
        ds = [d for d in sorted(glob.glob(os.path.join("runs", f"*-{name}")))
              if os.path.exists(os.path.join(d, "eval-final.csv"))]
        if not ds:
            raise FileNotFoundError(f"runs/*-{name}/eval-final.csv")
        x = pd.read_csv(os.path.join(ds[-1], "eval-final.csv"))
        x = x[x["mode"] == "sto"]
        fr.append(_tag(x, L, "sto"))
    return pd.concat(fr, ignore_index=True)


# ---- IL ----
def _il(method, L):
    if "il" not in _c:
        _c["il"] = B.il_groups({}, _wt())
    fr = [df[df["mode"] == "sto"] for meta, df in _c["il"]
          if meta["algo"] == method and meta["encoder"] == "virchow2" and meta["L"] == L]
    if not fr:
        raise FileNotFoundError(f"IL {method} L{L}")
    return pd.concat([_tag(x, L, "sto") for x in fr], ignore_index=True)


# ---- VLM（det，默认排布，navigate-7，step）----
def _vlm(provider, L):
    if "vlm" not in _c:
        import vlm_report as V
        _c["vlm"] = V.load()
        _c["vlm_layout"] = V.DEFAULT_LAYOUT
    d = _c["vlm"]
    d = d[(d["provider"] == provider) & (d["interface"] == "step") & (d["prompt"] == "navigate-7")
          & (d["mode"] == "det") & (d["tag"] == "") & (d["layout"] == _c["vlm_layout"][provider])
          & (d["levels"].astype(str) == L)]
    if d.empty:
        raise FileNotFoundError(f"vlm {provider} L{L}")
    return _tag(d, L, "det")


# ---- 参照（policies CSV）----
REFDIRS = sorted(glob.glob("records/*/policies")) + ["results/refs45/policies"]
REF = {   # 方法 -> (文件名头, 后缀)
    "random": ("random", ""), "bfs": ("bfs", ""),
    "classifier-descent": ("classifier-descent-virchow2", ""),
    "classifier-beam@b2": ("classifier-beam-virchow2", "-b2"),
    "classifier-beam@b8": ("classifier-beam-virchow2", "-b8"),
    "exhaustive-level@k2": ("exhaustive-level-virchow2", "-k2"),
    "surprise-scan": ("surprise-scan-virchow2", ""),
    "exhaustive(gigapath-flash)": ("exhaustive-gigapath-flash", ""),
    "abmil@5": ("abmil-virchow2", "-k5"),
}


def ref_files(method, L):
    head, suf = REF[method]
    Ls = "null" if L == "full" else L
    return [f for d in REFDIRS for f in glob.glob(os.path.join(d, f"{head}-c16val-L{Ls}{suf}.csv"))]


def _ref(method, L):
    fs = ref_files(method, L)
    if not fs:
        raise FileNotFoundError(f"ref {method} L{L}")
    return _tag(pd.read_csv(fs[-1]), L, "ref")


METHODS = ["random", "bfs", "ppo", "ppo-ent0.01", "ppo-tuned", "dagger-bfs", "vlm-deepseek", "vlm-qwen",
           "ppo-tuned-cls", "ppo-tuned-z4", "ppo-tuned-z4-cls", "bc-bfs", "dqn", "rppo", "qrdqn",
           "abmil@5", "classifier-descent", "classifier-beam@b2", "classifier-beam@b8",
           "exhaustive-level@k2", "surprise-scan", "exhaustive(gigapath-flash)"]


def episodes(method, L):
    k = (method, L)
    if k in _c:
        return _c[k]
    if method in RL:
        d = _rl(method, L)
    elif method in ("bc-bfs", "dagger-bfs"):
        d = _il(method, L)
    elif method.startswith("vlm-"):
        d = _vlm(method[4:], L)
    elif method in REF:
        d = _ref(method, L)
    else:
        raise KeyError(method)
    _c[k] = d
    return d


def window_scores(method, L):
    d = episodes(method, L)
    return d.groupby("wkey")["success"].mean()
