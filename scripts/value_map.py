"""
价值图：训好的 PPO critic 在粗层 tile 上的 V(s)，能不能分出「下面有肿瘤」（任务书 35-D；06 §18 K2）。

    python scripts/value_map.py --models main-ppo-virchow2-l7-s0 main-ppo-virchow2-lfull-s0 \\
        gap-D-ent-l7-s1 --out_dir results/value-maps \\
        --report_dir records/<date>-visuals-probes/value-maps --heat_slides test_001 test_033

对每个模型（levels / 其余环境键读它自己的 `runs/<dir>/config.yaml`）、c16 val 每张切片：
  - 窗口根：L = 数字时取 z_s = z_target − L + 1 层的**每个格**（不只可解窗口——只取可解窗口
    时 k=0 全是正样本，AUC 无定义；`solvable` 列标出该根是否在可解窗口表里）；L = full 时只有
    (z_whole, 0, 0) 一个根。
  - 根往下 k = 0 … 3 层、窗口内的每个**整数格**（前景格：特征缓存里有的；背景格跳过，与 25 的探针
    同口径）：把 agent 放到该格（按 env 的窗口上界夹，与 reset / zoom 的边界处理同一套），用
    `env._get_state()` 构造观测（feature + pos + afterstate，训练同口径），`policy.predict_values`。
  - `tumor_below` = 该格子树在 z_target 层含成功位置（`subtree_positive`，25 探针的标签口径）。
输出 `value-map-<model>.csv`（slide, z, x, y, k, V, V_random, tumor_below, root, solvable；体积大，
放 `--out_dir`，不进仓库）与汇总表 `value-auc.csv`（进 `--report_dir`）：
  每个模型 × k：n_pos / n_neg、AUC_V、AUC_random（同结构、随机初始化、未训练的策略的 V；种子 0）、
  AUC_encoder（同一批格子的原始 virchow2 特征上、train 切片同口径取样训的逻辑回归，val 测；
  25 的 `make_lr` + StandardScaler）。AUC_random 另给「与方向无关」的 max(AUC, 1 − AUC)。
另出 4 张热图（`--heat_slides` 两张 × k = 1、2）：每张一行三个模型的 V 叠在缩略图上，色标按模型
在两张切片 × 两层上统一（不同模型的 V 量纲不同，不跨模型统一）。
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from histogym.data.slide_dataset import dataset_for  # noqa: E402
from histogym.data.windows import load_windows_csv, subtree_positive  # noqa: E402
from histogym.data.windows import success_positions as _success_positions  # noqa: E402
from histogym.envs.histo_env import HistoEnv  # noqa: E402

ENV_KEYS = ("max_step", "success_reward", "step_penalty", "tau",
            "reward_mode", "shaping_weight", "shaping_dist_cap", "gamma_shaping",
            "levels", "target_offset", "obs_size",
            "obs_mode", "feature_root", "encoder", "obs_context", "tau_by_class",
            "start", "bundle_cache", "feature_zero", "action_set", "terminate_on")
K_MAX = 3


SUCC_CACHE = "results/succ-cache"


def cached_success_positions(env, name=None):
    """= histogym.data.windows.success_positions，结果按 (slide, tile, offset, τ) 存盘复用
    （macro 切片现算要 5–15 s，D / E / F / G 四组反复用同一批切片）。"""
    if name is not None and name != env._slide_name():
        env._use_slide(env._slide_index(name))
    name = env._slide_name()
    path = os.path.join(SUCC_CACHE, f"{name}-t{env.tile_size}-o{env.target_offset}"
                                    f"-tau{env.tau:g}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["sx"], z["sy"]
    sx, sy = _success_positions(env)
    os.makedirs(SUCC_CACHE, exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, sx=sx, sy=sy)
    os.replace(tmp, path)
    return sx, sy


success_positions = cached_success_positions


def run_dir(name):
    return sorted(glob.glob(f"runs/*-{name}"))[0]


def load_run(name, device="cpu"):
    from train_agent import load_model
    d = run_dir(name)
    cfg = yaml.safe_load(open(os.path.join(d, "config.yaml")))
    model = load_model(sorted(glob.glob(os.path.join(d, "checkpoint", "*_final.zip")))[0],
                       device=device)
    return cfg, model


def build_env(cfg, split, levels="cfg"):
    """feature + afterstate 的 env（特征走 mmap）；levels 不给就用 config 的。"""
    kwargs = {k: cfg[k] for k in ENV_KEYS if k in cfg}
    if levels != "cfg":
        kwargs["levels"] = levels
    kwargs["feature_store_mode"] = "mmap"
    ds = dataset_for(cfg, split)
    img, xml = ds[0]
    env = HistoEnv(img, xml, cfg["tile_size"], cfg["result_path"], verbose=0,
                   slides=list(ds), labels=ds.labels, **kwargs)
    return env, ds


def obs_at(env, pos):
    """把 agent 放到 pos（按窗口上界夹）后的观测（各键 copy）。不改 episode 计数。"""
    env.agent_pos = env._clamp_window([int(pos[0]), pos[1], pos[2]])
    return {k: np.array(v, copy=True) for k, v in env._get_state().items()}


def stack_obs(obs_list):
    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}


def random_policy_like(model, seed=0):
    """同结构、随机初始化、未训练的策略（下界对照）。"""
    import torch
    torch.manual_seed(seed)
    pol = type(model.policy)(model.observation_space, model.action_space,
                             lambda _: 3e-4, **model.policy_kwargs)
    return pol.to(model.device).eval()


def values(policy, obs_batch):
    import torch
    with torch.no_grad():
        ot, _ = policy.obs_to_tensor(obs_batch)
        return policy.predict_values(ot).cpu().numpy().reshape(-1)


def hidden(policy, obs_batch):
    """-> dict(pi1, pi2, vf1, vf2, V)：两个两层 MLP 每层激活（Tanh 之后）与 V。"""
    import torch
    out = {}
    with torch.no_grad():
        ot, _ = policy.obs_to_tensor(obs_batch)
        feats = policy.extract_features(ot)
        if isinstance(feats, tuple):
            f_pi, f_vf = feats
        else:
            f_pi = f_vf = feats
        for tag, net, x in (("pi", policy.mlp_extractor.policy_net, f_pi),
                            ("vf", policy.mlp_extractor.value_net, f_vf)):
            i = 0
            for layer in net:
                x = layer(x)
                if not isinstance(layer, torch.nn.Linear):
                    i += 1
                    out[f"{tag}{i}"] = x.cpu().numpy()
            if tag == "vf":
                out["V"] = policy.value_net(x).cpu().numpy().reshape(-1)
    return out


def slide_cells(env, name, k_max=K_MAX):
    """-> list of (root(z_s, x0, y0), z, x, y, k, tumor_below)：一张切片要评的全部前景格。"""
    env.reset(options={"slide": name})
    store, z_t = env.feature_store, env.z_target
    sx, sy = success_positions(env)
    z_s = env._z_s()
    out = []
    grids = {}
    for k in range(k_max + 1):
        z = z_s + k
        if z > z_t:
            break
        _, idx = store.level_arrays(name, z)
        n_y, n_x = idx.shape
        grids[k] = (idx >= 0, subtree_positive(sx, sy, z_t - z, n_x, n_y))
    # 根：z_s 层的每个格（背景根也走一遍——各层的前景不嵌套，背景根下面可以有前景格；
    # 背景根自己不进 k=0 的样本，因为下面只收前景格）
    n_y0, n_x0 = grids[0][0].shape
    roots = [(z_s, 0, 0)] if env.levels is None else [
        (z_s, x, y) for y in range(n_y0) for x in range(n_x0)]
    for root in roots:
        for k, (fg, pos) in grids.items():
            s = 2 ** k
            n_y, n_x = fg.shape
            if env.levels is None:
                xs, ys = range(n_x), range(n_y)
            else:
                xs = range(root[1] * s, min((root[1] + 1) * s, n_x))
                ys = range(root[2] * s, min((root[2] + 1) * s, n_y))
            for y in ys:
                for x in xs:
                    if fg[y, x]:
                        out.append((root, z_s + k, x, y, k, bool(pos[y, x])))
    return out


def encoder_xy(env, names, k_max=K_MAX):
    """同口径的格子（每层全部前景格）的原始特征与标签 -> {k: (X, y, slide)}。"""
    out = {}
    for name in names:
        env.reset(options={"slide": name})
        sx, sy = success_positions(env)
        z_s = env._z_s()
        for k in range(k_max + 1):
            z = z_s + k
            if z > env.z_target:
                break
            feats, idx = env.feature_store.level_arrays(name, z)
            n_y, n_x = idx.shape
            pos = subtree_positive(sx, sy, env.z_target - z, n_x, n_y)
            fg = idx >= 0
            ys, xs = np.nonzero(fg)
            X = np.asarray(feats[idx[ys, xs]], dtype=np.float32)
            out.setdefault(k, []).append((X, pos[ys, xs].astype(int), name, xs, ys))
    return out


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def evaluate(name, args):
    cfg, model = load_run(name)
    env, ds = build_env(cfg, "val")
    rand = random_policy_like(model)
    solv = load_windows_csv(cfg["windows_csv"])
    rows = []
    for si, slide in enumerate(ds.names):
        cells = slide_cells(env, slide)
        sol = set(solv.get(slide, {}).get(env.levels, []))
        v, vr = [], []
        cur_root, batch = None, []

        def flush():
            if batch:
                ob = stack_obs(batch)
                v.extend(values(model.policy, ob))
                vr.extend(values(rand, ob))
                batch.clear()

        for root, z, x, y, k, lab in cells:
            if root != cur_root:
                env.reset(options={"slide": slide, "window": root})
                cur_root = root
            batch.append(obs_at(env, (z, x, y)))
            if len(batch) >= 512:
                flush()
        flush()
        for (root, z, x, y, k, lab), a, b in zip(cells, v, vr):
            rows.append({"slide": slide, "z": z, "x": x, "y": y, "k": k, "V": round(float(a), 5),
                         "V_random": round(float(b), 5), "tumor_below": int(lab),
                         "root": "%d %d %d" % root, "solvable": int(root in sol)})
        if si % 10 == 0:
            print(f"[value_map] {name} {si + 1}/{len(ds.names)} {slide}: {len(cells)} cells",
                  flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"value-map-{name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows))

    # 编码器上界：train 切片同口径的格子训 LR，val 上与 V 同一批格子测
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    env_tr, ds_tr = build_env(cfg, "train")
    tr = encoder_xy(env_tr, ds_tr.names)
    va = encoder_xy(env, ds.names)
    env_tr.close()
    table = []
    for k in sorted(va):
        sub = [r for r in rows if r["k"] == k]
        y = np.array([r["tumor_below"] for r in sub])
        row = {"model": name, "levels": "full" if env.levels is None else env.levels, "k": k,
               "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
               "auc_V": auc(y, [r["V"] for r in sub]),
               "auc_random": auc(y, [r["V_random"] for r in sub])}
        row["auc_random_abs"] = (max(row["auc_random"], 1 - row["auc_random"])
                                 if row["auc_random"] == row["auc_random"] else float("nan"))
        ss = [r for r in sub if r["solvable"]]
        row["n_in_solvable"] = len(ss)
        row["auc_V_in_solvable"] = auc([r["tumor_below"] for r in ss], [r["V"] for r in ss])
        Xtr = np.concatenate([it[0] for it in tr[k]])
        ytr = np.concatenate([it[1] for it in tr[k]])
        Xva = np.concatenate([it[0] for it in va[k]])
        yva = np.concatenate([it[1] for it in va[k]])
        row["n_train_pos"], row["n_train_neg"] = int(ytr.sum()), int((ytr == 0).sum())
        if len(np.unique(ytr)) == 2 and len(np.unique(yva)) == 2:
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(
                sc.transform(Xtr), ytr)
            row["auc_encoder"] = auc(yva, clf.decision_function(sc.transform(Xva)))
        else:
            row["auc_encoder"] = float("nan")
        assert len(yva) == len(y) and int(yva.sum()) == row["n_pos"], (len(yva), len(y))
        table.append(row)
        print("[value_map] " + " ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                                        for a, b in row.items()), flush=True)
    env.close()
    return table


def heatmaps(models, slides, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from plot_windows import save_png
    from render_episode import SideRenderer, polygons

    data = {m: pd.read_csv(os.path.join(args.out_dir, f"value-map-{m}.csv")) for m in models}
    lim = {}
    for m, df in data.items():
        sub = df[df["slide"].isin(slides) & df["k"].isin([1, 2])]
        lim[m] = (float(sub["V"].quantile(0.02)), float(sub["V"].quantile(0.98)))
    cfg, _ = load_run(models[0])
    env, _ = build_env(cfg, "val")
    rend = SideRenderer(env, args.thumb_level)
    T = env.tile_size
    for slide in slides:
        env.reset(options={"slide": slide})
        zt = rend._level()
        tx, ty = env.dz.level_tiles[zt]
        thumb = rend.mosaic(zt, 0, tx - 1, 0, ty - 1)
        w, h = env.dz.level_dimensions[zt]
        for k in (1, 2):
            fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 5.4))
            for ax, m in zip(np.atleast_1d(axes), models):
                df = data[m]
                sub = df[(df["slide"] == slide) & (df["k"] == k)]
                ax.imshow(thumb, extent=(0, tx * T, ty * T, 0))
                if len(sub):
                    z = int(sub["z"].iloc[0])
                    f = T * 2.0 ** (zt - z)
                    n_x, n_y = env.dz.level_tiles[z]
                    grid = np.full((n_y, n_x), np.nan)
                    grid[sub["y"].to_numpy(), sub["x"].to_numpy()] = sub["V"].to_numpy()
                    im = ax.imshow(grid, extent=(0, n_x * f, n_y * f, 0), cmap="viridis",
                                   vmin=lim[m][0], vmax=lim[m][1], alpha=0.72,
                                   interpolation="nearest")
                    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
                kk = 2.0 ** (zt - env.z_target)
                for c in polygons(env.tumor_union_dz_all[env.z_target]):
                    ax.plot(c[:, 0] * kk, c[:, 1] * kk, color="red", lw=1.0)
                ax.set_xlim(0, w), ax.set_ylim(h, 0)
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_title(f"{m}\nV(s) at k={k} (z={z if len(sub) else '?'}); red = tumour",
                             fontsize=8.5)
            fig.suptitle(f"{slide} ({env.labels.get(slide, '?')}): critic value per cell, "
                         f"k={k} levels below the window root", fontsize=10)
            fig.tight_layout()
            save_png(fig, os.path.join(args.report_dir, f"value-heat-{slide}-k{k}.png"),
                     colors=96, dpi=90)
    env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="run 名（runs/*-<名>）")
    p.add_argument("--out_dir", default="results/value-maps")
    p.add_argument("--report_dir", required=True)
    p.add_argument("--heat_slides", nargs="*", default=[])
    p.add_argument("--thumb_level", default="z_whole+2")
    p.add_argument("--heat_only", action="store_true")
    args = p.parse_args()
    os.makedirs(args.report_dir, exist_ok=True)
    if not args.heat_only:
        table = []
        for name in args.models:
            table += evaluate(name, args)
        path = os.path.join(args.report_dir, "value-auc.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            for r in table:
                w.writerow({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()})
        print("wrote", path)
    if args.heat_slides:
        heatmaps(args.models, args.heat_slides, args)


if __name__ == "__main__":
    main()
