"""
线性探针（任务书 25-A；06 §14.2 #3）：冻结编码器的 tile 特征里有没有「这格下面有肿瘤」的信息。

标签口径（唯一口径）：
    对切片 s、层 z（z_s(L) ≤ z ≤ z_target，k = z − z_s ∈ {0..L−1}，k=0 最粗）、整数 tile (x, y)：
    y = 1 ⇔ 该 tile 的子树在 z_target 层含至少一个**成功位置**。
    成功位置 = z_target 半格网格 {(i+0.5, j+0.5)} 上 overlap ≥ τ_class 的位置
    （`histogym.data.windows.success_positions`，与 `measure_slides.py` 同一段代码）；
    判定：成功位置中心 (xs + 0.5, ys + 0.5) 落在 [x·2^d, (x+1)·2^d) × [y·2^d, (y+1)·2^d)，
    d = z_target − z（`histogym.data.windows.subtree_positive`）。

表 1 · tile 探针（`probe-<encoder>-<set>.csv`）：
  - 样本：只取前景 tile（缓存里有特征的）；每层每张切片正样本全取，负样本随机下采样到
    3 × n_pos（seed 0；n_neg 不够就全取）。
  - 特征：缓存特征，StandardScaler 只在 train 上 fit。
  - 模型：LogisticRegression(C=1, max_iter=2000, class_weight="balanced")，每个 k 一个 +
    一个 pooled（k 的 one-hot 附加在特征后）。
  - 划分：train 切片训、val 切片测；另在 train 上按切片 GroupKFold(4) 报 CV AUC。
  - 指标：ROC AUC；val 上 precision@k（k = 该层 val 正样本数）。

表 2 · 方向探针（`probe-direction-<encoder>-<set>.csv`；v0.3.0 及以前叫 `probe-direction.csv`）：
  - 状态：固定评估窗口表（`--eval_windows`，L 档）上每个窗口的 BFS 最短路上的每个非终止状态。
  - 输入：obs 的 context（6·D）+ feature（D）+ pos（3），与 PPO 看到的一样（afterstate）。
  - 标签：BFS 最优动作集合 = 使「到最近成功态的 BFS 距离」减 1 的动作（`BFSPolicy.search`）。
  - 模型：同样的 LR，one-vs-rest 7 个二分类（「a 是否最优」），argmax 打分；train 切片的窗口
    训、val 切片的窗口测；报「argmax ∈ 最优集合」的比例，按 k 分组。
    参照：总选 ZOOM_IN、在 6 个非 STAY 动作里均匀随机（期望 = |最优集合| / 6）。
    横移子表（lat_*）：只看「至少一个横移动作最优」的状态，argmax 只在 UP/DOWN/LEFT/RIGHT
    四个打分里取，命中 = 落在最优集合里；参照 = 四个里均匀随机。ZOOM_IN 几乎总在最优集合里
    （半格几何让横移可以推迟），全动作的命中率因此没有区分度，横移子表才是「往哪边走」。

v0.3.9（任务书 35-E；下面的参数都不给时 = 旧行为，输出逐位相同）——策略 / 价值隐藏层探针：
  --model <run 名或 zip> --layer enc,pi1,pi2,vf1,vf2（逗号分隔，默认 enc）：
      pi1 / pi2 / vf1 / vf2 = SB3 `MultiInputPolicy` 的 `mlp_extractor.policy_net` / `value_net`
      两层（Tanh 之后）的激活。输入 = 与训练同口径的观测（feature + pos + afterstate）：表 1 的每块
      tile 放进**包含它的那个窗口**（窗口 L = `--model_levels`，默认该 run 的 config；full = 整张）
      后用 env 构造观测；表 2 的状态本来就是 env 的观测。enc = 旧口径（表 1 单块 tile 的缓存特征；
      表 2 观测拼接）。表 1 的样本与旧行为是**同一批 tile**（同一个 rng、同样的取样顺序）。
      每个 layer 各写一份 csv：`probe-<tag>-<layer>.csv`、`probe-direction-<tag>-<layer>.csv`
      （layer = enc 且没给 --model 时文件名不带后缀 = 旧文件名）。
  --random_init：换成同结构、随机初始化、未训练的策略（种子 0）——「随机 MLP」对照；
  --shuffle_labels：训练标签打乱（种子 0）后再训探针，val 标签不动——「打乱标签」对照；
  --dir_levels：表 2 用哪一档的评估窗口（默认 = --levels；`null` = full）；
  --dir_cache <npz>：表 2 的状态（观测 + 最优动作集合）缓存，多个 layer / 模型共用，省掉重复的 BFS；
  --no_pooled：表 1 不做 pooled 模型；
  --fast_bfs：表 2 判「动作 a 是否最优」改用深度受限 BFS（从落点出发 d0 − 1 步内有没有成功态；
      与原来「落点的 BFS 距离 == d0 − 1」等价，L ≥ 7 时快一个量级）；--no_cv：跳过 train 上的分组 CV。

v0.3.11（任务书 37-C）——子格探针 `--question child`（不给 = 上面的行为，输出逐位相同）：
  样本：`--levels` 档内每个**非目标层**的前景 tile（k = z − z_s ∈ {0..L−2}），四个子格
      （z+1 层的 TL / TR / BL / BR，`subtree_positive` 口径）里至少一个的子树含成功位置；都不含的跳过。
      每张切片每层最多取 `--child_cap` 块（seed 0 随机；默认 60）。
  标签（四分类）：含成功位置的子格只有一个 → 就是它；多个 → 从该 tile 的整数位置在它所在的
      `--levels` 档窗口里做 BFS（`BFSPolicy.search`），最短路终点那个成功位置落在哪个子格就取哪个；
      终点不在本 tile 的子树里（邻居子树更近）→ 取成功位置最多的那个子格（`fallback` 计数打印）。
      标签只依赖几何与 `--levels`，同一 `--levels` 的不同模型用的是同一批 tile、同一份标签。
  输入：enc = 观测拼接（context 6D + feature D + pos 3，同表 2 的 enc）；pi1 / pi2 / vf1 / vf2 =
      该观测过 `--model` 的隐藏层；观测在 `--model_levels` 档里包含该 tile 的窗口内构造（同表 1）。
  模型：StandardScaler + 多项 LR（C=1，class_weight=balanced），每个 k 一个 + 全部 k 合并一个
      （某 k 的 train 或 val 样本 < 20 时只进合并，任务书 §3 #5）。
  指标：val 上 argmax == 标签的比例（`value`；均匀猜 0.25）；`all_action_hit` 列 = argmax 落在
      任一「含成功位置」的子格的比例（宽口径，均匀猜 = 含成功位置子格数 / 4 的均值，另起
      `child_any_uniform` 行）；`majority` 行 = 总猜 train 里最多的那一类。
  `child_hit_single` 行：同一个模型只在「恰好一个子格含成功位置」的 val 样本上的命中率（标签无歧义；
      多子格样本的标签受 BFS 并列裁决影响——ZOOM_IN 保持视野中心不变，肿瘤盖住 tile 中心时最短路的
      终点正落在四个子格的交点上，按 floor 归到右下格，`majority` 行因此远高于 0.25）。
  输出 `probe-child-<tag>[-rand|-shuf].csv`，列同 35 的 `probe-layers.csv`，`question = child_hit`。

用法（27 会换 --encoder 重跑）:
    CUDA_VISIBLE_DEVICES=1 python scripts/probe_features.py --split_csv splits/mini32.csv \\
        --feature_root ~/data/features/historl --encoder resnet50 --tile_size 256 \\
        --target_offset 1 --levels 5 --tau_by_class "macro=0.5,micro=0.1,itc=0.05" \\
        --eval_windows splits/mini32-eval-windows.csv --out_dir records/<date>-diagnosis
"""

import argparse
import csv
import os
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from histogym.data.feature_store import FeatureStore
from histogym.data.slide_dataset import read_split_csv
from histogym.data.windows import load_windows_csv, subtree_positive, success_positions
from histogym.envs.histo_env import HistoEnv
from histogym.policies import BFSPolicy

TILE_COLUMNS = ["k", "z", "n_train_pos", "n_train_neg", "n_val_pos", "n_val_neg",
                "auc_train", "auc_cv", "auc_val", "prec_at_k_val"]
DIR_COLUMNS = ["k", "n_train", "n_val", "acc_train", "acc_val", "zoom_in_val",
               "uniform_val", "mean_opt_set_val",
               "n_lat_train", "n_lat_val", "lat_acc_train", "lat_acc_val", "lat_uniform_val"]
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "ZOOM_IN", "ZOOM_OUT", "STAY"]


def parse_tau_by_class(text):
    out = {}
    for part in (text or "").split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = float(v)
    return out or None


def make_lr():
    return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")


def safe_auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def precision_at_k(y, s):
    y = np.asarray(y)
    k = int(y.sum())
    if k == 0:
        return float("nan")
    top = np.argsort(-np.asarray(s), kind="stable")[:k]
    return float(y[top].mean())


# ---------------- 表 1：tile 探针 ----------------

def collect_tiles(env, store, name, levels, rng, featurize=None, want_enc=True):
    """-> list of (k, z, X (n, D) float32, y (n,))：一张切片每层的前景样本（已下采样）。"""
    env._use_slide(env._slide_index(name))
    sx, sy = success_positions(env)
    z_t = env.z_target
    z_s = z_t - levels + 1
    if z_s < env.STATE_D:
        warnings.warn(f"{name}: z_s {z_s} < z_init {env.STATE_D}，只取 z_init 以下的层")
    out = []
    for z in range(max(z_s, env.STATE_D), z_t + 1):
        feats, idx = store.level_arrays(name, z)
        n_y, n_x = idx.shape
        pos_grid = subtree_positive(sx, sy, z_t - z, n_x, n_y)
        fg = idx >= 0
        rows_pos = idx[fg & pos_grid]
        rows_neg = idx[fg & ~pos_grid]
        n_pos = len(rows_pos)
        n_keep = min(len(rows_neg), 3 * n_pos)
        rows_neg = rng.choice(rows_neg, size=n_keep, replace=False) if n_keep else rows_neg[:0]
        rows = np.concatenate([rows_pos, rows_neg]).astype(int)
        y = np.concatenate([np.ones(n_pos, int), np.zeros(n_keep, int)])
        if featurize is None:
            X = feats[rows].astype(np.float32)
        else:       # v0.3.9：同一批 tile，特征换成策略隐藏层激活（dict layer -> (n, d)）
            ys_fg, xs_fg = np.nonzero(fg)
            row2xy = np.zeros((len(feats), 2), dtype=int)
            row2xy[idx[ys_fg, xs_fg]] = np.stack([xs_fg, ys_fg], axis=1)
            X = featurize(name, z, row2xy[rows], feats[rows].astype(np.float32)
                          if want_enc else None)
        out.append((z - z_s, z, X, y, int(pos_grid.sum()), int((~fg & pos_grid).sum())))
    return out


def tile_probe(args, env, store, train_names, val_names, featurize=None, layers=None):
    """layers 给了（v0.3.9）就返回 {layer: rows}，每个 layer 用同一批样本各训一遍；
    不给 = 旧行为，返回 rows。"""
    rng = np.random.default_rng(0)
    data = {"train": {}, "val": {}}   # k -> list of (name, z, X, y)
    bg_pos = 0
    for split, names in (("train", train_names), ("val", val_names)):
        for name in names:
            for k, z, X, y, n_pos_all, n_pos_bg in collect_tiles(
                    env, store, name, args.levels, rng, featurize,
                    want_enc=layers is None or "enc" in layers):
                data[split].setdefault(k, []).append((name, z, X, y))
                bg_pos += n_pos_bg
            print(f"[probe] {split} {name} collected", flush=True)
    if bg_pos:
        print(f"[probe] 注意：{bg_pos} 个正标签 tile 在缓存里是背景（无特征），未进样本")
    if layers is None:
        return _tile_probe_fit(args, data, None)
    return {layer: _tile_probe_fit(args, data, layer) for layer in layers}


def _tile_probe_fit(args, data, layer):
    shuffle = np.random.default_rng(0) if getattr(args, "shuffle_labels", False) else None
    no_cv = getattr(args, "no_cv", False)

    def stack(split, k):
        items = data[split].get(k, [])
        if not items:
            return None
        X = np.concatenate([it[2] if layer is None else it[2][layer] for it in items])
        y = np.concatenate([it[3] for it in items])
        g = np.concatenate([[it[0]] * len(it[3]) for it in items])
        zs = sorted({it[1] for it in items})
        return X, y, g, zs

    ks = sorted(set(data["train"]) | set(data["val"]))
    rows = []
    pooled = {"train": [], "val": []}
    for k in ks:
        tr, va = stack("train", k), stack("val", k)
        Xtr, ytr, gtr, zs = tr
        Xva, yva, _, _ = va
        if shuffle is not None:
            ytr = shuffle.permutation(ytr)
        scaler = StandardScaler().fit(Xtr)
        Xtr_s, Xva_s = scaler.transform(Xtr), scaler.transform(Xva)
        t0 = time.perf_counter()
        clf = make_lr().fit(Xtr_s, ytr)
        s_tr = clf.decision_function(Xtr_s)
        s_va = clf.decision_function(Xva_s)
        # 按切片分组 4 折 CV（只在 train 上）
        cv_scores = np.full(len(ytr), np.nan)
        for fi, (a, b) in enumerate(() if no_cv else GroupKFold(n_splits=4).split(Xtr, ytr, gtr)):
            sc = StandardScaler().fit(Xtr[a])
            m = make_lr().fit(sc.transform(Xtr[a]), ytr[a])
            cv_scores[b] = m.decision_function(sc.transform(Xtr[b]))
        row = {"k": k, "z": "/".join(str(z) for z in zs),
               "n_train_pos": int(ytr.sum()), "n_train_neg": int((ytr == 0).sum()),
               "n_val_pos": int(yva.sum()), "n_val_neg": int((yva == 0).sum()),
               "auc_train": safe_auc(ytr, s_tr), "auc_cv": float("nan") if no_cv else safe_auc(ytr, cv_scores),
               "auc_val": safe_auc(yva, s_va), "prec_at_k_val": precision_at_k(yva, s_va)}
        rows.append(row)
        print(f"[probe] k={k} z={row['z']} train {row['n_train_pos']}/{row['n_train_neg']} "
              f"val {row['n_val_pos']}/{row['n_val_neg']} AUC train {row['auc_train']:.3f} "
              f"cv {row['auc_cv']:.3f} val {row['auc_val']:.3f} "
              f"p@k {row['prec_at_k_val']:.3f} ({time.perf_counter() - t0:.1f}s)", flush=True)
        pooled["train"].append((k, Xtr, ytr, gtr))
        pooled["val"].append((k, Xva, yva))

    if getattr(args, "no_pooled", False):     # v0.3.9：只要分层模型
        return rows
    # pooled：所有层一起，k 的 one-hot 附加在（标准化后的）特征后
    nk = len(ks)

    def pool(items):
        X = np.concatenate([it[1] for it in items])
        y = np.concatenate([it[2] for it in items])
        kk = np.concatenate([[it[0]] * len(it[2]) for it in items])
        return X, y, kk

    Xtr, ytr, ktr = pool(pooled["train"])
    Xva, yva, kva = pool(pooled["val"])
    gtr = np.concatenate([it[3] for it in pooled["train"]])
    onehot = lambda kk: np.eye(nk, dtype=np.float32)[[ks.index(v) for v in kk]]
    scaler = StandardScaler().fit(Xtr)
    Ptr = np.hstack([scaler.transform(Xtr), onehot(ktr)])
    Pva = np.hstack([scaler.transform(Xva), onehot(kva)])
    clf = make_lr().fit(Ptr, ytr)
    s_tr, s_va = clf.decision_function(Ptr), clf.decision_function(Pva)
    cv_scores = np.full(len(ytr), np.nan)
    for a, b in (() if no_cv else GroupKFold(n_splits=4).split(Xtr, ytr, gtr)):
        sc = StandardScaler().fit(Xtr[a])
        m = make_lr().fit(np.hstack([sc.transform(Xtr[a]), onehot(ktr[a])]), ytr[a])
        cv_scores[b] = m.decision_function(np.hstack([sc.transform(Xtr[b]), onehot(ktr[b])]))
    rows.append({"k": "pooled", "z": "all",
                 "n_train_pos": int(ytr.sum()), "n_train_neg": int((ytr == 0).sum()),
                 "n_val_pos": int(yva.sum()), "n_val_neg": int((yva == 0).sum()),
                 "auc_train": safe_auc(ytr, s_tr), "auc_cv": float("nan") if no_cv else safe_auc(ytr, cv_scores),
                 "auc_val": safe_auc(yva, s_va), "prec_at_k_val": precision_at_k(yva, s_va)})
    # pooled 模型在每个 k 上的 val AUC（与分层模型对照，报告 §5 用）
    for k in ks:
        m = kva == k
        rows.append({"k": f"pooled@{k}", "z": "",
                     "n_train_pos": int(ytr[ktr == k].sum()),
                     "n_train_neg": int((ytr[ktr == k] == 0).sum()),
                     "n_val_pos": int(yva[m].sum()), "n_val_neg": int((yva[m] == 0).sum()),
                     "auc_train": safe_auc(ytr[ktr == k], s_tr[ktr == k]),
                     "auc_cv": safe_auc(ytr[ktr == k], cv_scores[ktr == k]),
                     "auc_val": safe_auc(yva[m], s_va[m]),
                     "prec_at_k_val": precision_at_k(yva[m], s_va[m])})
    return rows


def branch_rule(rows, min_pos=30):
    """分支规则（任务书 25 §2 步骤 1 第 6 点、§4 #3）：取正样本 ≥ min_pos 的有效层里最粗的两层
    （默认就是 k=0、1），val AUC 均值 < 0.70 → H1，否则 H2。"""
    layer = [r for r in rows if isinstance(r["k"], int)]
    valid = [r for r in layer if r["n_val_pos"] >= min_pos and r["n_train_pos"] >= min_pos]
    use = sorted(valid, key=lambda r: r["k"])[:2]
    mean_auc = float(np.mean([r["auc_val"] for r in use])) if use else float("nan")
    gap = float(np.mean([r["auc_train"] - r["auc_val"] for r in layer]))
    return {"branch": "H1" if mean_auc < 0.70 else "H2", "mean_auc": mean_auc,
            "used_k": [r["k"] for r in use], "gap_train_val": gap}


# ---------------- 表 2：方向探针 ----------------

def bfs_dist(pol, pos):
    plan = pol.search(start=pos)
    return None if plan is None else len(plan)


def within(pol, start, depth):
    """从 start 出发 ≤ depth 步内有没有成功态（深度受限 BFS；--fast_bfs）。"""
    env = pol.env
    start = pol._key(start)
    if pol._is_success(start):
        return True
    seen, frontier = {start}, [start]
    for _ in range(depth):
        nxt = []
        for s in frontier:
            for a in range(env.n_actions):
                t = pol._key(env.transition(list(s), a))
                if t in seen:
                    continue
                if pol._is_success(t):
                    return True
                seen.add(t)
                nxt.append(t)
        frontier = nxt
    return False


def collect_direction(env, windows, fast=False):
    """-> list of dict(name, k, x (obs 拼接), opt (7,) bool)。env 是 feature + afterstate。
    fast（v0.3.9）：最优性用 within(落点, d0 − 1) 判，d0 = 最短路上剩余步数（与 bfs_dist 等价）。"""
    out = []
    for name, w in windows:
        obs, _ = env.reset(options={"slide": name, "window": tuple(w)})
        pol = BFSPolicy(env)
        plan = pol.search()
        if plan is None:
            print(f"[direction] {name} {w}: BFS 不可解，跳过", flush=True)
            continue
        for i_step, a_star in enumerate(plan):
            pos = list(env.agent_pos)
            opt = np.zeros(env.n_actions, dtype=bool)
            if fast:
                d0 = len(plan) - i_step
                for a in range(env.n_actions):
                    t = env.transition(list(pos), a)
                    opt[a] = pol._key(t) != pol._key(pos) and within(pol, t, d0 - 1)
            else:
                d0 = bfs_dist(pol, pos)
                for a in range(env.n_actions):
                    t = env.transition(list(pos), a)
                    dt = 0 if pol._is_success(pol._key(t)) else bfs_dist(pol, t)
                    opt[a] = dt is not None and dt == d0 - 1
            assert opt[a_star], (name, w, pos, a_star)
            x = np.concatenate([obs["context"], obs["feature"], obs["pos"]]).astype(np.float32)
            out.append({"name": name, "k": int(pos[0]) - env.window[0], "x": x, "opt": opt})
            obs, _, term, trunc, _ = env.step(a_star)
            if term:
                break
    return out


def direction_states(args, cfg_env, train_ds, val_ds, eval_table, levels):
    """表 2 的状态（v0.3.9 抽出来；--dir_cache 给了就读 / 写 npz）。
    -> {split: dict(x (n, 7D+3), opt (n, 7), k (n,))}"""
    cache = getattr(args, "dir_cache", None)
    if cache and os.path.exists(cache):
        z = np.load(cache)
        print(f"[direction] 读缓存 {cache}")
        return {sp: {"x": z[f"{sp}_x"], "opt": z[f"{sp}_opt"], "k": z[f"{sp}_k"]}
                for sp in ("train", "val")}
    out = {}
    for split, ds in (("train", train_ds), ("val", val_ds)):
        env = HistoEnv(ds[0][0], ds[0][1], args.tile_size, "/tmp/histo_probe_results",
                       verbose=0, slides=list(ds.items), labels=ds.labels, **cfg_env)
        wins = [(n, w) for n in ds.names for w in eval_table.get(n, {}).get(levels, [])]
        t0 = time.perf_counter()
        ss = collect_direction(env, wins, fast=getattr(args, "fast_bfs", False))
        print(f"[direction] {split}: {len(wins)} windows -> {len(ss)} states "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)
        env.close()
        out[split] = {"x": np.stack([s["x"] for s in ss]),
                      "opt": np.stack([s["opt"] for s in ss]),
                      "k": np.array([s["k"] for s in ss])}
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)) or ".", exist_ok=True)
        np.savez(cache, **{f"{sp}_{key}": v for sp, d in out.items() for key, v in d.items()})
    return out


def direction_probe(args, cfg_env, train_ds, val_ds, eval_table, levels=None, transform=None,
                    states=None):
    """transform（v0.3.9）：x (n, 7D+3) -> 探针输入（隐藏层激活）；不给 = 旧行为。"""
    st = states or direction_states(args, cfg_env, train_ds, val_ds, eval_table,
                                    args.levels if levels is None else levels[0])
    samples = {sp: [{"k": int(k)} for k in st[sp]["k"]] for sp in ("train", "val")}
    Xtr, Ytr = st["train"]["x"], st["train"]["opt"]
    Xva, Yva = st["val"]["x"], st["val"]["opt"]
    if transform is not None:
        Xtr, Xva = transform(Xtr), transform(Xva)
    if getattr(args, "shuffle_labels", False):
        Ytr = Ytr[np.random.default_rng(0).permutation(len(Ytr))]
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s = scaler.transform(Xtr), scaler.transform(Xva)
    S_tr = np.full(Ytr.shape, -np.inf)
    S_va = np.full(Yva.shape, -np.inf)
    for a in range(Ytr.shape[1]):
        if len(np.unique(Ytr[:, a])) < 2:
            continue   # 该动作在 train 里从没（或总是）最优：不参与 argmax
        m = make_lr().fit(Xtr_s, Ytr[:, a].astype(int))
        S_tr[:, a] = m.decision_function(Xtr_s)
        S_va[:, a] = m.decision_function(Xva_s)
    hit_tr = Ytr[np.arange(len(Ytr)), S_tr.argmax(1)]
    hit_va = Yva[np.arange(len(Yva)), S_va.argmax(1)]
    k_tr = np.array([s["k"] for s in samples["train"]])
    k_va = np.array([s["k"] for s in samples["val"]])
    zoom_va = Yva[:, 4]
    uni_va = Yva[:, :6].sum(1) / 6.0
    # 横移子表
    LAT = slice(0, 4)
    lat_tr, lat_va = Ytr[:, LAT].any(1), Yva[:, LAT].any(1)
    lhit_tr = Ytr[np.arange(len(Ytr)), S_tr[:, LAT].argmax(1)]
    lhit_va = Yva[np.arange(len(Yva)), S_va[:, LAT].argmax(1)]
    luni_va = Yva[:, LAT].sum(1) / 4.0

    def frac(v, m):
        return float(v[m].mean()) if m.any() else float("nan")

    rows = []
    for k in sorted(set(k_tr) | set(k_va)) + ["all"]:
        mt = np.ones_like(k_tr, bool) if k == "all" else k_tr == k
        mv = np.ones_like(k_va, bool) if k == "all" else k_va == k
        lt, lv = mt & lat_tr, mv & lat_va
        rows.append({"k": k, "n_train": int(mt.sum()), "n_val": int(mv.sum()),
                     "acc_train": float(hit_tr[mt].mean()) if mt.any() else float("nan"),
                     "acc_val": float(hit_va[mv].mean()) if mv.any() else float("nan"),
                     "zoom_in_val": float(zoom_va[mv].mean()) if mv.any() else float("nan"),
                     "uniform_val": float(uni_va[mv].mean()) if mv.any() else float("nan"),
                     "mean_opt_set_val": float(Yva[mv].sum(1).mean()) if mv.any()
                     else float("nan"),
                     "n_lat_train": int(lt.sum()), "n_lat_val": int(lv.sum()),
                     "lat_acc_train": frac(lhit_tr, lt), "lat_acc_val": frac(lhit_va, lv),
                     "lat_uniform_val": frac(luni_va, lv)})
    return rows


# ---------------- v0.3.11（任务书 37-C）：子格探针 ----------------

CHILD_COLUMNS = ["model", "question", "k", "layer", "variant", "value", "train", "n_val",
                 "n_val_pos", "uniform", "all_action_hit"]


def child_label(env, pol, tile, flags, counts, z_t):
    """-> (label 0..3 = TL/TR/BL/BR, used_bfs, fallback)。flags / counts: (2, 2) [dy, dx]。"""
    z, x, y = tile
    pos_children = np.flatnonzero(flags.ravel())
    if len(pos_children) == 1:
        return int(pos_children[0]), False, False
    plan = pol.search(start=[z, x, y])
    if plan is not None:
        pos = [z, x, y]
        for a in plan:
            pos = env.transition(pos, a)
        if int(pos[0]) == z_t:
            s = 2 ** (z_t - z - 1)
            cx, cy = int((pos[1] + 0.5) // s), int((pos[2] + 0.5) // s)
            if cx >> 1 == x and cy >> 1 == y and flags[cy & 1, cx & 1]:
                return int((cy & 1) * 2 + (cx & 1)), True, False
    return int(np.argmax(np.where(flags, counts, -1).ravel())), True, True


def collect_child(args, geo_env, store, names, rng, obs_fn):
    """-> dict(k, y, any (n, 4) bool, multi, X {layer: (n, d)})：一组切片的子格探针样本。"""
    out = {"k": [], "y": [], "any": [], "multi": [], "X": {}}
    n_bfs = n_fb = 0
    for name in names:
        geo_env._use_slide(geo_env._slide_index(name))
        sx, sy = success_positions(geo_env)
        z_t = geo_env.z_target
        z_s = z_t - args.levels + 1
        zr = geo_env._z_s()
        pol = BFSPolicy(geo_env)
        t0 = time.perf_counter()
        for z in range(max(z_s, geo_env.STATE_D), z_t):
            _, idx = store.level_arrays(name, z)
            n_y, n_x = idx.shape
            n_x1, n_y1 = geo_env.dz.level_tiles[z + 1]
            s1 = 2 ** (z_t - z - 1)
            cnt = np.zeros((2 * n_y, 2 * n_x), dtype=np.int32)
            if len(sx):
                cx = np.floor((np.asarray(sx) + 0.5) / s1).astype(int)
                cy = np.floor((np.asarray(sy) + 0.5) / s1).astype(int)
                ok = (cx >= 0) & (cx < min(n_x1, 2 * n_x)) & (cy >= 0) & (cy < min(n_y1, 2 * n_y))
                np.add.at(cnt, (cy[ok], cx[ok]), 1)
            blk = cnt.reshape(n_y, 2, n_x, 2).transpose(0, 2, 1, 3)       # (n_y, n_x, dy, dx)
            ys_c, xs_c = np.nonzero((idx >= 0) & (blk.reshape(n_y, n_x, 4) > 0).any(2))
            if len(xs_c) > args.child_cap:
                keep = np.sort(rng.choice(len(xs_c), size=args.child_cap, replace=False))
                xs_c, ys_c = xs_c[keep], ys_c[keep]
            if not len(xs_c):
                continue
            tiles, ys = [], []
            for x, y in zip(xs_c.tolist(), ys_c.tolist()):
                counts = blk[y, x]
                flags = counts > 0
                if flags.sum() > 1:
                    geo_env._set_window((zr, x >> (z - zr), y >> (z - zr)))
                lab, used, fb = child_label(geo_env, pol, (z, x, y), flags, counts, z_t)
                n_bfs += used
                n_fb += fb
                tiles.append((z, x, y))
                ys.append(lab)
                out["any"].append(flags.ravel().copy())
                out["multi"].append(bool(flags.sum() > 1))
            X = obs_fn(name, z, np.asarray([(t[1], t[2]) for t in tiles]))
            for layer, v in X.items():
                out["X"].setdefault(layer, []).append(v)
            out["k"] += [z - z_s] * len(tiles)
            out["y"] += ys
        print(f"[child] {name} collected ({time.perf_counter() - t0:.1f}s, 累计 {len(out['y'])} 样本)",
              flush=True)
    print(f"[child] {len(out['y'])} 样本；多子格 {int(np.sum(out['multi']))}（BFS {n_bfs}，"
          f"回退到「成功位置最多的子格」{n_fb}）", flush=True)
    return {"k": np.asarray(out["k"]), "y": np.asarray(out["y"]),
            "any": np.asarray(out["any"], dtype=bool).reshape(-1, 4),
            "multi": np.asarray(out["multi"], dtype=bool),
            "X": {layer: np.concatenate(v) for layer, v in out["X"].items()}}


def child_fit(args, tr, va, layer, model_name, variant):
    rows = []
    ks = sorted(set(tr["k"].tolist()) | set(va["k"].tolist()))
    shuffle = np.random.default_rng(0) if args.shuffle_labels else None
    for k in ks + ["all"]:
        mt = np.ones(len(tr["k"]), bool) if k == "all" else tr["k"] == k
        mv = np.ones(len(va["k"]), bool) if k == "all" else va["k"] == k
        if mt.sum() < 20 or mv.sum() < 20 or len(np.unique(tr["y"][mt])) < 2:
            print(f"[child] {layer} k={k}: train {int(mt.sum())} / val {int(mv.sum())} 不足，只进合并")
            continue
        Xtr, ytr = tr["X"][layer][mt], tr["y"][mt]
        Xva, yva = va["X"][layer][mv], va["y"][mv]
        if shuffle is not None:
            ytr_fit = shuffle.permutation(ytr)
        else:
            ytr_fit = ytr
        t0 = time.perf_counter()
        scaler = StandardScaler().fit(Xtr)
        clf = make_lr().fit(scaler.transform(Xtr), ytr_fit)
        p_tr = clf.predict(scaler.transform(Xtr))
        p_va = clf.predict(scaler.transform(Xva))
        maj = int(np.bincount(ytr, minlength=4).argmax())
        base = {"model": model_name, "k": k, "n_val": int(mv.sum()),
                "n_val_pos": int(va["multi"][mv].sum())}
        rows.append(dict(base, question="child_hit", layer=layer, variant=variant,
                         value=float((p_va == yva).mean()), train=float((p_tr == ytr).mean()),
                         uniform=0.25,
                         all_action_hit=float(va["any"][mv][np.arange(len(p_va)), p_va].mean())))
        # 只有一个子格含成功位置的样本（标签无歧义，不涉及 BFS 的并列裁决）：同一个模型在这个子集上的命中率
        st, sv = ~tr["multi"][mt], ~va["multi"][mv]
        if sv.sum() >= 20:
            rows.append(dict(base, question="child_hit_single", layer=layer, variant=variant,
                             n_val=int(sv.sum()), n_val_pos=0,
                             value=float((p_va[sv] == yva[sv]).mean()),
                             train=float((p_tr[st] == ytr[st]).mean()) if st.any() else float("nan"),
                             uniform=0.25, all_action_hit=float("nan")))
            if layer == args._first_layer and variant != "shuf":
                rows.append(dict(base, question="child_hit_single", layer="—", variant="majority",
                                 n_val=int(sv.sum()), n_val_pos=0,
                                 value=float((yva[sv] == maj).mean()),
                                 train=float((ytr[st] == maj).mean()) if st.any() else float("nan"),
                                 uniform=0.25, all_action_hit=float("nan")))
        if layer == args._first_layer and variant != "shuf":
            rows.append(dict(base, question="child_hit", layer="—", variant="majority",
                             value=float((yva == maj).mean()), train=float((ytr == maj).mean()),
                             uniform=0.25, all_action_hit=float(va["any"][mv][:, maj].mean())))
            rows.append(dict(base, question="child_any_uniform", layer="—", variant="uniform",
                             value=float(va["any"][mv].mean()), train=float(tr["any"][mt].mean()),
                             uniform=0.25, all_action_hit=float("nan")))
        print(f"[child] {layer} {variant} k={k} n {int(mt.sum())}/{int(mv.sum())} "
              f"acc train {(p_tr == ytr).mean():.3f} "
              f"val {(p_va == yva).mean():.3f} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return rows


def child_main(args, layers, tag, store, geo_env, train_ds, val_ds, labels, tau_by_class):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from histogym.data.windows import parse_levels
    from value_map import (cached_success_positions, hidden, load_run, obs_at,
                           random_policy_like, stack_obs)
    globals()["success_positions"] = cached_success_positions
    cfg, model = load_run(args.model)
    policy = random_policy_like(model) if args.random_init else model.policy
    policy.set_training_mode(False)
    hid = [v for v in layers if v != "enc"]
    variant = "rand" if args.random_init else ("shuf" if args.shuffle_labels else "trained")
    suffix = {"trained": "", "rand": "-rand", "shuf": "-shuf"}[variant]
    m_levels = (parse_levels(args.model_levels) if args.model_levels is not None
                else cfg.get("levels"))
    items = train_ds.items + val_ds.items
    obs_env = HistoEnv(items[0][0], items[0][1], args.tile_size, "/tmp/histo_probe_results",
                       verbose=0, slides=items, labels=labels, levels=m_levels,
                       target_offset=args.target_offset, tau_by_class=tau_by_class,
                       max_step=10 ** 6, obs_mode="feature", feature_root=args.feature_root,
                       encoder=args.encoder, obs_context="afterstate",
                       feature_store_mode="mmap", start=cfg.get("start", "whole"))

    def obs_fn(name, z, xy):
        obs_env.reset(options={"slide": name})
        z_s = obs_env._z_s()
        d = max(int(z) - z_s, 0)
        roots = np.zeros_like(xy) if m_levels is None else xy >> d
        out, cur, batch = {}, None, []
        for i in np.lexsort((roots[:, 1], roots[:, 0])):
            r = (z_s, int(roots[i, 0]), int(roots[i, 1]))
            if r != cur:
                obs_env.reset(options={"slide": name, "window": r})
                cur = r
            batch.append((int(i), obs_at(obs_env, (z, int(xy[i, 0]), int(xy[i, 1])))))
        order = np.argsort([b[0] for b in batch])
        obs = stack_obs([batch[j][1] for j in order])
        if "enc" in layers:
            out["enc"] = np.concatenate([obs["context"], obs["feature"], obs["pos"]],
                                        axis=1).astype(np.float32)
        if hid:
            h = hidden(policy, obs)
            for v in hid:
                out[v] = h[v].astype(np.float32)
        return out

    rng = np.random.default_rng(0)
    tr = collect_child(args, geo_env, store, train_ds.names, rng, obs_fn)
    va = collect_child(args, geo_env, store, val_ds.names, rng, obs_fn)
    for sp, d in (("train", tr), ("val", va)):
        print(f"[child] {sp} 标签分布 TL/TR/BL/BR：全部 {np.bincount(d['y'], minlength=4).tolist()}，"
              f"单子格 {np.bincount(d['y'][~d['multi']], minlength=4).tolist()}", flush=True)
    args._first_layer = layers[0]
    name = f"{args.model} (L={'full' if m_levels is None else m_levels}; tiles L={args.levels})"
    rows = []
    for layer in layers:
        rows += child_fit(args, tr, va, layer, name, variant)
    path = os.path.join(args.out_dir, f"probe-child-{tag}{suffix}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CHILD_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("%.4f" % r[c] if isinstance(r[c], float) else r[c])
                        for c in CHILD_COLUMNS})
    print("wrote", path)


def write_rows(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 4) if isinstance(r[c], float) else r[c]) for c in cols})
    print("wrote", path)


class _DS:
    """最小的切片清单（名单 + 路径 + 标签），省得依赖 config。"""

    def __init__(self, root, rows):
        self.names = [r["slide"] for r in rows]
        self.labels = {r["slide"]: r.get("label") for r in rows}
        self.items = [(os.path.join(root, f"{n}.tif"), os.path.join(root, f"{n}.xml"))
                      for n in self.names]

    def __getitem__(self, i):
        return self.items[i]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split_csv", required=True)
    p.add_argument("--data_root", default=None,
                   help="默认由 split_csv 的名字推 data/camelyon16-<set>")
    p.add_argument("--feature_root", default="~/data/features/historl")
    p.add_argument("--encoder", default="resnet50")
    p.add_argument("--tile_size", type=int, default=256)
    p.add_argument("--target_offset", type=int, default=1)
    p.add_argument("--levels", type=int, default=5)
    p.add_argument("--tau_by_class", default="macro=0.5,micro=0.1,itc=0.05")
    p.add_argument("--eval_windows", default=None,
                   help="固定评估窗口表；给了才做方向探针（表 2）")
    p.add_argument("--min_pos", type=int, default=30, help="分支判定的每层最少正样本数")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tag", default=None, help="输出文件名后缀，默认 <encoder>-<set>")
    p.add_argument("--skip_tile", action="store_true", help="只做方向探针（表 2）")
    # ---- v0.3.9（任务书 35-E）：都不给 = 旧行为 ----
    p.add_argument("--model", default=None, help="run 名（runs/*-<名>）：取它的 _final.zip 与 config")
    p.add_argument("--layer", default="enc", help="enc,pi1,pi2,vf1,vf2 的逗号分隔子集")
    p.add_argument("--model_levels", default=None,
                   help="表 1 构造观测时的窗口 L（数字 / null）；默认该 run config 的 levels")
    p.add_argument("--dir_levels", default=None, help="表 2 的评估窗口档（数字 / null）；默认 --levels")
    p.add_argument("--dir_cache", default=None, help="表 2 状态缓存 npz")
    p.add_argument("--fast_bfs", action="store_true")
    p.add_argument("--no_cv", action="store_true")
    p.add_argument("--no_pooled", action="store_true", help="表 1 不做 pooled 模型（省内存）")
    p.add_argument("--random_init", action="store_true")
    p.add_argument("--shuffle_labels", action="store_true")
    p.add_argument("--skip_direction", action="store_true")
    # ---- v0.3.11（任务书 37-C）----
    p.add_argument("--question", choices=["default", "child"], default="default",
                   help="child = 子格探针（四个子格哪个含成功位置；需要 --model）")
    p.add_argument("--child_cap", type=int, default=60,
                   help="--question child：每张切片每层最多取多少块 tile")
    args = p.parse_args()
    layers = [v.strip() for v in args.layer.split(",") if v.strip()]
    if args.model is None and layers != ["enc"]:
        p.error("--layer 不是 enc 时需要 --model")
    new_mode = (args.model is not None or args.shuffle_labels or args.dir_levels is not None
                or args.dir_cache or args.fast_bfs or args.no_cv or args.no_pooled
                or args.skip_direction or args.question == "child")

    set_name = os.path.splitext(os.path.basename(args.split_csv))[0]
    root = args.data_root or os.path.join("data", f"camelyon16-{set_name}")
    tag = args.tag or f"{args.encoder}-{set_name}"
    os.makedirs(args.out_dir, exist_ok=True)
    tau_by_class = parse_tau_by_class(args.tau_by_class)
    train_ds = _DS(root, read_split_csv(args.split_csv, "train"))
    val_ds = _DS(root, read_split_csv(args.split_csv, "val"))
    labels = {**train_ds.labels, **val_ds.labels}

    store = FeatureStore(args.feature_root, args.encoder, args.tile_size, args.target_offset,
                         **({"mode": "mmap"} if new_mode else {}))   # v0.3.9：新模式走 mmap 省内存
    geo_env = HistoEnv(train_ds[0][0], train_ds[0][1], args.tile_size,
                       "/tmp/histo_probe_results", verbose=0,
                       slides=train_ds.items + val_ds.items, labels=labels,
                       levels=args.levels, target_offset=args.target_offset,
                       tau_by_class=tau_by_class, max_step=10 ** 6)
    if args.question == "child":
        if args.model is None:
            p.error("--question child 需要 --model")
        child_main(args, layers, tag, store, geo_env, train_ds, val_ds, labels, tau_by_class)
        return
    if new_mode:
        new_main(args, layers, tag, store, geo_env, train_ds, val_ds, labels, tau_by_class)
        return
    if not args.skip_tile:
        t0 = time.perf_counter()
        rows = tile_probe(args, geo_env, store, train_ds.names, val_ds.names)
        write_rows(os.path.join(args.out_dir, f"probe-{tag}.csv"), TILE_COLUMNS, rows)
        br = branch_rule(rows, args.min_pos)
        print(f"[probe] tile probe done {time.perf_counter() - t0:.1f}s")
        print(f"[probe] 分支: {br['branch']} (val AUC 均值 k={br['used_k']} = "
              f"{br['mean_auc']:.3f}; auc_train − auc_val 均值 {br['gap_train_val']:.3f})")
    geo_env.close()

    if args.eval_windows:
        cfg_env = dict(levels=args.levels, target_offset=args.target_offset,
                       tau_by_class=tau_by_class, max_step=10 ** 6, obs_mode="feature",
                       feature_root=args.feature_root, encoder=args.encoder,
                       obs_context="afterstate")
        drows = direction_probe(args, cfg_env, train_ds, val_ds,
                                load_windows_csv(args.eval_windows))
        # v0.3.1（27-D）：文件名带 tag（<encoder>-<set>），七个编码器 × 两个数据集不互相覆盖
        write_rows(os.path.join(args.out_dir, f"probe-direction-{tag}.csv"), DIR_COLUMNS, drows)
        for r in drows:
            print(f"[direction] k={r['k']} n {r['n_train']}/{r['n_val']} acc train "
                  f"{r['acc_train']:.3f} val {r['acc_val']:.3f} | zoom_in {r['zoom_in_val']:.3f} "
                  f"uniform {r['uniform_val']:.3f} || lateral n {r['n_lat_train']}/"
                  f"{r['n_lat_val']} acc train {r['lat_acc_train']:.3f} val "
                  f"{r['lat_acc_val']:.3f} uniform {r['lat_uniform_val']:.3f}")


def new_main(args, layers, tag, store, geo_env, train_ds, val_ds, labels, tau_by_class):
    """v0.3.9（任务书 35-E）：隐藏层探针 / 对照。"""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from histogym.data.windows import parse_levels
    # 成功位置按切片缓存到磁盘（value_map.cached_success_positions；数值与现算相同，只省时间）
    from value_map import cached_success_positions
    globals()["success_positions"] = cached_success_positions
    policy = cfg = None
    if args.model:
        from value_map import hidden, load_run, random_policy_like
        cfg, model = load_run(args.model)
        policy = random_policy_like(model) if args.random_init else model.policy
        policy.set_training_mode(False)
    hid = [v for v in layers if v != "enc"]
    suffix = ("-rand" if args.random_init else "") + ("-shuf" if args.shuffle_labels else "")
    D = store.feature_dim(train_ds.names[0])

    def acts(obs):
        h = hidden(policy, obs)
        return {v: h[v].astype(np.float32) for v in hid}

    def obs_from_x(X):      # 表 2 的 x = [context (6D), feature (D), pos (3)]
        return {"context": X[:, :6 * D], "feature": X[:, 6 * D:7 * D], "pos": X[:, 7 * D:]}

    def env_for(levels):
        kw = dict(levels=levels, target_offset=args.target_offset, tau_by_class=tau_by_class,
                  max_step=10 ** 6, obs_mode="feature", feature_root=args.feature_root,
                  encoder=args.encoder, obs_context="afterstate", feature_store_mode="mmap",
                  start=(cfg or {}).get("start", "whole"))
        return kw

    # ---- 表 1 ----
    if not args.skip_tile:
        featurize = None
        if hid:
            m_levels = (parse_levels(args.model_levels) if args.model_levels is not None
                        else cfg.get("levels"))
            items = train_ds.items + val_ds.items
            obs_env = HistoEnv(items[0][0], items[0][1], args.tile_size,
                               "/tmp/histo_probe_results", verbose=0, slides=items,
                               labels=labels, **env_for(m_levels))
            from value_map import obs_at, stack_obs

            def featurize(name, z, xy, X_enc):
                obs_env.reset(options={"slide": name})
                z_s = obs_env._z_s()
                d = max(int(z) - z_s, 0)
                roots = (np.zeros_like(xy) if m_levels is None else xy >> d)
                order = np.lexsort((roots[:, 1], roots[:, 0]))
                out = {v: np.zeros((len(xy), 256), np.float32) for v in hid}
                cur, batch, where = None, [], []

                def flush():
                    if batch:
                        h = acts(stack_obs(batch))
                        for v in hid:
                            if out[v].shape[1] != h[v].shape[1]:
                                out[v] = np.zeros((len(xy), h[v].shape[1]), np.float32)
                            out[v][where] = h[v]
                        batch.clear()
                        where.clear()

                for i in order:
                    r = (z_s, int(roots[i, 0]), int(roots[i, 1]))
                    if r != cur:
                        obs_env.reset(options={"slide": name, "window": r})
                        cur = r
                    batch.append(obs_at(obs_env, (z, int(xy[i, 0]), int(xy[i, 1]))))
                    where.append(int(i))
                    if len(batch) >= 512:
                        flush()
                flush()
                if X_enc is not None:
                    out["enc"] = X_enc
                return out
        elif layers == ["enc"]:
            def featurize(name, z, xy, X_enc):
                return {"enc": X_enc}
        t0 = time.perf_counter()
        res = tile_probe(args, geo_env, store, train_ds.names, val_ds.names, featurize, layers)
        for layer, rows in res.items():
            write_rows(os.path.join(args.out_dir, f"probe-{tag}-{layer}{suffix}.csv"),
                       TILE_COLUMNS, rows)
            for r in rows:
                if isinstance(r["k"], int):
                    print(f"[probe] {layer}{suffix} k={r['k']} val AUC {r['auc_val']:.4f} "
                          f"(train {r['auc_train']:.4f}) n_val {r['n_val_pos']}/{r['n_val_neg']}")
        print(f"[probe] tile probe done {time.perf_counter() - t0:.1f}s")
    geo_env.close()

    # ---- 表 2 ----
    if args.eval_windows and not args.skip_direction:
        d_levels = parse_levels(args.dir_levels) if args.dir_levels is not None else args.levels
        cfg_env = env_for(d_levels)
        states = direction_states(args, cfg_env, train_ds, val_ds,
                                  load_windows_csv(args.eval_windows), d_levels)
        for layer in layers:
            tf = None if layer == "enc" else (
                lambda X, layer=layer: np.concatenate(
                    [acts(obs_from_x(X[i:i + 1024]))[layer] for i in range(0, len(X), 1024)]))
            drows = direction_probe(args, cfg_env, train_ds, val_ds, None, transform=tf,
                                    states=states)
            write_rows(os.path.join(args.out_dir, f"probe-direction-{tag}-{layer}{suffix}.csv"),
                       DIR_COLUMNS, drows)
            r = drows[-1]
            print(f"[direction] {layer}{suffix} all: n {r['n_train']}/{r['n_val']} acc val "
                  f"{r['acc_val']:.3f} | lateral n {r['n_lat_train']}/{r['n_lat_val']} acc train "
                  f"{r['lat_acc_train']:.3f} val {r['lat_acc_val']:.3f} "
                  f"uniform {r['lat_uniform_val']:.3f}")


if __name__ == "__main__":
    main()
