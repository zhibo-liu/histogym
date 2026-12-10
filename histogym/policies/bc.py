"""模仿学习参照 `bc-bfs` / `dagger-bfs` 的数据部分（任务书 29 §5 F2，06 §15.3 F2）。

  - 专家 = `BFSPolicy`：在 `transition` 图上找到最近成功态的**字典序最小**最短路
    （BFS 按动作号 0..6 顺序展开，第一个到达的目标沿父指针回溯 = 字典序最小的最短动作序列；
    它的后缀从中间状态出发也是字典序最小最短路）⇒ 「多个最优动作时取 transition 顺序
    第一个」。一次搜索给出整条路上每个状态的标签，全部记进 memo。
  - 标签只依赖 (slide, window, pos)，与编码器无关；`BFSLabeler` 可用进程池并行，worker 里
    是**只有几何**的 HistoEnv（obs_mode=pixel 但从不取观测，不解码 tile）。
  - `StateDataset`：状态按 (slide, window, pos) 去重，重复出现只加权重（DAgger 聚合数据集
    里的重复状态 ⇔ 等价的样本权重）；观测按 PPO 的 Dict 存（feature / context fp16，pos fp32）。
"""

import multiprocessing as mp
import os

import numpy as np

from histogym.policies.bfs_oracle import BFSPolicy


def state_key(pos):
    return (int(pos[0]), round(float(pos[1]), 2), round(float(pos[2]), 2))


# ---------------- 专家标签 ----------------

_W = {}   # worker 全局：env


def _worker_init(env_kwargs, slides, labels, bfs_max_states):
    from histogym.envs.histo_env import HistoEnv
    _W["env"] = HistoEnv(slides[0][0], slides[0][1], env_kwargs.pop("tile_size"),
                         "/tmp/histo_bc_results", verbose=0, slides=slides, labels=labels,
                         **env_kwargs)
    _W["max_states"] = bfs_max_states


def _label_task(task):
    """task = (slide, window, [pos_key, ...]) -> list of (slide, window, pos_key, action|None)，
    含每次搜索路上的全部后缀状态。"""
    slide, window, keys = task
    env = _W["env"]
    env._use_slide(env._slide_index(slide))
    env._set_window(tuple(window))
    return _search_many(env, slide, tuple(window), keys, _W["max_states"])


def _search_many(env, slide, window, keys, max_states):
    out = {}
    for k in keys:
        if k in out:
            continue
        pol = BFSPolicy(env, max_states=max_states)
        plan = pol.search(start=list(k))
        if plan is None:
            out[k] = None
            continue
        cur = list(k)
        for a in plan:
            ck = state_key(cur)
            if ck not in out:
                out[ck] = a
            cur = env.transition(cur, a)
    return [(slide, window, k, a) for k, a in out.items()]


class BFSLabeler:
    """memo: (slide, window, pos_key) -> 最优动作（字典序最小最短路的第一步）或 None。"""

    def __init__(self, env_kwargs, slides, labels, workers=8, bfs_max_states=None):
        self.memo = {}
        self.env_kwargs = dict(env_kwargs)
        self.slides = list(slides)
        self.labels = dict(labels)
        self.workers = int(workers)
        self.max_states = bfs_max_states
        self._pool = None

    def _ensure_pool(self):
        # spawn：worker 不继承主进程的特征缓存 / CUDA 上下文（fork 会让每个 worker 的 RSS
        # 记上主进程的 COW 页）；每次 label() 结束就关池，worker 的几何只在标注期间占内存
        if self._pool is None:
            ctx = mp.get_context("spawn")
            self._pool = ctx.Pool(self.workers, initializer=_worker_init,
                                  initargs=(dict(self.env_kwargs), self.slides, self.labels,
                                            self.max_states))
        return self._pool

    def label(self, requests, max_states=None):
        """requests: iterable of (slide, window, pos_key)。补全 memo，返回 memo。
        max_states 覆盖本次搜索的状态上限（DAgger 学生状态用，超限的状态标 None、不进训练）。"""
        if max_states is not None and max_states != self.max_states:
            self.close()
            self.max_states = max_states
        todo = {}
        for s, w, k in requests:
            if (s, tuple(w), k) not in self.memo:
                todo.setdefault((s, tuple(w)), set()).add(k)
        if not todo:
            return self.memo
        tasks = [(s, w, sorted(ks)) for (s, w), ks in todo.items()]
        pool = self._ensure_pool()
        # 同一张切片的任务排在一起，worker 各自只建少数几张切片的几何
        tasks.sort(key=lambda t: t[0])
        for res in pool.imap_unordered(_label_task, tasks, chunksize=8):
            for s, w, k, a in res:
                self.memo.setdefault((s, w, k), a)
        self.close()
        return self.memo

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None


# ---------------- 数据集 ----------------

class StateDataset:
    def __init__(self):
        self.index = {}       # (slide, window, pos_key) -> row
        self.feature, self.context, self.pos = [], [], []
        self.weight, self.keys = [], []

    def __len__(self):
        return len(self.keys)

    def add(self, key, obs, w=1.0):
        i = self.index.get(key)
        if i is not None:
            self.weight[i] += w
            return i
        i = len(self.keys)
        self.index[key] = i
        self.keys.append(key)
        self.feature.append(np.asarray(obs["feature"], dtype=np.float16))
        self.context.append(np.asarray(obs["context"], dtype=np.float16)
                            if "context" in obs else None)
        self.pos.append(np.asarray(obs["pos"], dtype=np.float32))
        self.weight.append(float(w))
        return i

    def arrays(self, memo):
        """-> (feature, context|None, pos, actions, weights)，只取有专家标签的行。"""
        keep = [i for i, k in enumerate(self.keys) if memo.get(k) is not None]
        f = np.stack([self.feature[i] for i in keep])
        c = (np.stack([self.context[i] for i in keep])
             if keep and self.context[keep[0]] is not None else None)
        p = np.stack([self.pos[i] for i in keep])
        a = np.array([memo[self.keys[i]] for i in keep], dtype=np.int64)
        w = np.array([self.weight[i] for i in keep], dtype=np.float32)
        return f, c, p, a, w


def train_policy(policy, data, epochs, batch_size, lr, device, seed, log=print):
    """交叉熵（样本权重 = 去重后的出现次数）训 SB3 ActorCriticPolicy 的 actor 部分
    （features_extractor + mlp_extractor.policy_net + action_net）；value 头不动。"""
    import torch
    f, c, p, a, w = data
    g = torch.Generator().manual_seed(int(seed))
    params = (list(policy.features_extractor.parameters())
              + list(policy.mlp_extractor.policy_net.parameters())
              + list(policy.action_net.parameters()))
    if getattr(policy, "pi_features_extractor", None) is not None and \
            policy.pi_features_extractor is not policy.features_extractor:
        params += list(policy.pi_features_extractor.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    policy.set_training_mode(True)
    n = len(a)
    wt = torch.as_tensor(w)
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).numpy()
        tot, tot_w, correct = 0.0, 0.0, 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            obs = {"feature": torch.as_tensor(f[idx], dtype=torch.float32, device=device),
                   "pos": torch.as_tensor(p[idx], device=device)}
            if c is not None:
                obs["context"] = torch.as_tensor(c[idx], dtype=torch.float32, device=device)
            act = torch.as_tensor(a[idx], device=device)
            ww = wt[idx].to(device)
            dist = policy.get_distribution(obs)
            logp = dist.log_prob(act)
            loss = -(logp * ww).sum() / ww.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                pred = dist.distribution.probs.argmax(-1)
                correct += float(((pred == act).float() * ww).sum())
            tot += float(loss) * float(ww.sum())
            tot_w += float(ww.sum())
        hist.append({"epoch": ep, "loss": tot / tot_w, "acc": correct / tot_w})
        log(f"[bc] epoch {ep} loss {tot / tot_w:.4f} acc {correct / tot_w:.3f} (n={n})")
    policy.set_training_mode(False)
    return hist


def default_workers():
    return max(1, min(16, (os.cpu_count() or 8) // 4))
