"""`abmil` 参照（任务书 29 §5 F3，06 §15.3 F3）：ABMIL（Ilse et al. 2018，gated attention）
在 z_target 层 tile 特征上做 slide 级「有无肿瘤」分类；**定位口径**：注意力 top-k 的
z_target tile 里是否含成功态 → `abmil@k` 成功率。

  - 网络：Linear(D, 256) → ReLU → Dropout(0.25) → gated attention（V、U: 256 → 128，
    w: 128 → 1）→ softmax 池化 → Linear(256, 1)。
  - L < full 时只在窗口子树（z_target 层该窗口的 tile）内取 top-k；full = 全片。
  - steps = 1；tiles_observed = 子树（full 时全片）前景 tile 数（与 exhaustive 同口径）。
  - 成功判定同 exhaustive：候选 tile (i, j) 的半格位置 (i + 0.5, j + 0.5) 过 env 的
    `_compute_reward`，k 个里任一成功即成功。
"""

import numpy as np
import torch
import torch.nn as nn


class ABMIL(nn.Module):
    def __init__(self, dim, hidden=256, attn=128, dropout=0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.V = nn.Sequential(nn.Linear(hidden, attn), nn.Tanh())
        self.U = nn.Sequential(nn.Linear(hidden, attn), nn.Sigmoid())
        self.w = nn.Linear(attn, 1)
        self.cls = nn.Linear(hidden, 1)

    def attention(self, x):
        """x (n, D) -> (h (n, hidden), 未归一化注意力 a (n,))"""
        h = self.fc(x)
        a = self.w(self.V(h) * self.U(h)).squeeze(-1)
        return h, a

    def forward(self, x):
        h, a = self.attention(x)
        p = torch.softmax(a, dim=0)
        z = (p.unsqueeze(-1) * h).sum(0)
        return self.cls(z).squeeze(-1), a


def load_abmil(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ABMIL(ck["dim"], **ck.get("kwargs", {}))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


class AbmilPolicy:
    name = "abmil"

    def __init__(self, model_path, store, k=5):
        self.model = load_abmil(model_path)
        self.store = store
        self.k = int(k)
        self._att = {}      # slide -> 注意力 (n_fg,)，按缓存行号

    def _attention(self, name, z):
        key = (name, z)
        if key not in self._att:
            feats, _ = self.store.level_arrays(name, z)
            with torch.no_grad():
                _, a = self.model.attention(torch.as_tensor(feats.astype(np.float32)))
            self._att[key] = a.numpy()
        return self._att[key]

    def run(self, env, window, slide=None):
        env = env.unwrapped if hasattr(env, "unwrapped") else env
        opts = {"window": tuple(window)}
        if slide is not None:
            opts["slide"] = slide
        env.reset(options=opts)
        name = env._slide_name()
        z_t = env.z_target
        x_lo, x_hi, y_lo, y_hi = env._window_range(z_t)
        _, idx = self.store.level_arrays(name, z_t)
        sub = idx[y_lo:y_hi + 1, x_lo:x_hi + 1]
        fg = sub >= 0
        n_fg = int(fg.sum())
        if n_fg == 0:
            return {"steps": 1, "return": 0.0, "success": False, "tiles_stepped": 1,
                    "tiles_observed": 0}
        yy, xx = np.nonzero(fg)
        att = self._attention(name, z_t)[sub[yy, xx]]
        top = np.argsort(-att, kind="stable")[:self.k]
        success, r = False, 0.0
        for b in top:
            pos = [z_t, x_lo + int(xx[b]) + 0.5, y_lo + int(yy[b]) + 0.5]
            env.agent_pos = pos
            r = env._compute_reward(pos)
            if env.success:
                success = True
                break
        return {"steps": 1, "return": float(r), "success": success, "tiles_stepped": 1,
                "tiles_observed": n_fg}
