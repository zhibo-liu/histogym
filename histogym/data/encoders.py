"""
编码器注册表（任务书 27-A；06 §7、§14.4 D3/D4/D9）。

名字 → (输出维度, 输入边长, 归一化, 加载函数)。`scripts/extract_features.py --encoder <name>`
与吞吐冒烟都走这里；FeatureStore 只从 h5 attrs 读 `feature_dim`，不依赖名字。

统一接口：
    enc = load_encoder(name, device)        # -> Encoder
    feats = enc.encode(rgb_uint8)           # (B, S, S, 3) uint8 tensor -> float32 (B, dim) tensor
    # 或按任务书的写法：model, preprocess = ENCODERS[name]["load"](device)
    #                    feats = encode(model, preprocess, name, rgb_uint8)
输入：uint8 RGB，已由调用方缩放到 `input` 边长（extract_features.LevelTiles 用 PIL resize，
不做中心裁剪——tile 的整个视野都进编码器；与各 model card 的 Resize+CenterCrop 的出入见
任务书 27 报告 §5）。输出 **不做 L2 归一化**（与 v0.2.5 的 ResNet-50 口径一致）。

精度：`resnet50` 保持 v0.2.5 的 fp32 路径（逐位不变，tests/test_encoders.py 守着）；
病理编码器 `model.eval().half()` + `torch.autocast(fp16)`（Turing：不用 bf16、不装
xformers / flash-attn；注意力走 PyTorch SDPA 的 mem-efficient / math 内核）。

**离线**（CLAUDE.md、06 §14.4 D9）：本模块 import 时 `HF_HUB_OFFLINE=1`（setdefault）。
权重全部来自 `~/.cache/huggingface/hub`，缺文件直接报错，不下载。

与 model card 的约定（逐个核对过 `snapshots/*/README.md` / `config.json`）：
  resnet50        torchvision IMAGENET1K_V2，去 fc，avgpool 2048
  gigapath-flash  DINOv2-S/16（SwiGLU + LayerScale），CLS 384；卡片要 `gigapath` 包注册架构，
                  这里用 timm VisionTransformer 按权重形状重建（mlp_ratio 2048/384、SwiGLUPacked
                  + SiLU、init_values），strict 加载 `pytorch_model.bin`；输入 224（pos_embed 197）
  virchow2        ViT-H/14 reg4，CLS ‖ mean(patch tokens[5:]) = 2560
  uni2-h          ViT-g/14 形状（embed 1536, depth 24）reg8，CLS 1536
  h-optimus-0     ViT-g/14 reg4 dinov2，CLS 1536，自带 mean/std
  phikon-v2       transformers Dinov2Model ViT-L/16，last_hidden_state CLS 1024
  midnight        transformers Dinov2Model ViT-g/14，CLS 1536（卡片的分类嵌入是 CLS ‖ mean patch
                  3072；任务书定为只取 CLS），归一化 mean = std = 0.5
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HOPTIMUS = ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


# ---------------- 加载函数：device -> (model, forward)；forward(model, x_norm) -> (B, dim) ----

def _resnet50(device):
    from torchvision.models import ResNet50_Weights, resnet50
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()   # 去掉 fc，取 avgpool 输出 2048 维
    return model, lambda m, x: m(x)


def _timm_forward_pooled(m, x):
    return m(x)


def _gigapath_flash(device):
    import timm
    from huggingface_hub import hf_hub_download
    from timm.layers import SwiGLUPacked
    model = timm.create_model(
        "vit_small_patch16_224", pretrained=False, num_classes=0, img_size=224,
        init_values=1e-5, mlp_ratio=2048 / 384, mlp_layer=SwiGLUPacked,
        act_layer=torch.nn.SiLU, global_pool="token")
    path = hf_hub_download("prov-gigapath/prov-gigapath-flash", "pytorch_model.bin")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model, _timm_forward_pooled


def _virchow2(device):
    import timm
    from timm.layers import SwiGLUPacked
    model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                              mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)

    def fwd(m, x):
        out = m(x)                                   # (B, 1 + 4 + 256, 1280)
        return torch.cat([out[:, 0], out[:, 5:].mean(1)], dim=-1)
    return model, fwd


def _uni2h(device):
    import timm
    kw = {"img_size": 224, "patch_size": 14, "depth": 24, "num_heads": 24,
          "init_values": 1e-5, "embed_dim": 1536, "mlp_ratio": 2.66667 * 2,
          "num_classes": 0, "no_embed_class": True, "mlp_layer": timm.layers.SwiGLUPacked,
          "act_layer": torch.nn.SiLU, "reg_tokens": 8, "dynamic_img_size": True}
    model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw)
    return model, _timm_forward_pooled


def _hoptimus(device):
    import timm
    model = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True,
                              init_values=1e-5, dynamic_img_size=False)
    return model, _timm_forward_pooled


def _hf_dinov2(repo):
    def load(device):
        from transformers import AutoModel
        model = AutoModel.from_pretrained(repo)

        def fwd(m, x):
            return m(pixel_values=x).last_hidden_state[:, 0]
        return model, fwd
    return load


ENCODERS = {
    "resnet50":       dict(dim=2048, input=224, norm=IMAGENET, load=_resnet50, fp16=False),
    "gigapath-flash": dict(dim=384,  input=224, norm=IMAGENET, load=_gigapath_flash, fp16=True),
    "virchow2":       dict(dim=2560, input=224, norm=IMAGENET, load=_virchow2, fp16=True),
    "uni2-h":         dict(dim=1536, input=224, norm=IMAGENET, load=_uni2h, fp16=True),
    "h-optimus-0":    dict(dim=1536, input=224, norm=HOPTIMUS, load=_hoptimus, fp16=True),
    "phikon-v2":      dict(dim=1024, input=224, norm=IMAGENET, load=_hf_dinov2("owkin/phikon-v2"),
                           fp16=True),
    "midnight":       dict(dim=1536, input=224, norm=HALF, load=_hf_dinov2("kaiko-ai/midnight"),
                           fp16=True),
}
HF_REPOS = {
    "gigapath-flash": "prov-gigapath/prov-gigapath-flash",
    "virchow2": "paige-ai/Virchow2",
    "uni2-h": "MahmoodLab/UNI2-h",
    "h-optimus-0": "bioptimus/H-optimus-0",
    "phikon-v2": "owkin/phikon-v2",
    "midnight": "kaiko-ai/midnight",
}
ENCODER_INPUT = {k: v["input"] for k, v in ENCODERS.items()}


def weights_cached(name):
    """权重在本地缓存里吗（单测 skipif 用；resnet50 看 torch hub 缓存）。"""
    if name == "resnet50":
        d = os.path.join(torch.hub.get_dir(), "checkpoints")
        return os.path.isdir(d) and any(f.startswith("resnet50-") for f in os.listdir(d))
    repo = HF_REPOS[name]
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    snap = os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots")
    return os.path.isdir(snap) and any(os.listdir(snap))


class Encoder:
    """加载好的编码器：`encode(rgb_uint8 (B, S, S, 3)) -> float32 (B, dim)`（在 device 上）。"""

    def __init__(self, name, device):
        if name not in ENCODERS:
            raise KeyError(f"unknown encoder {name!r}; registered: {sorted(ENCODERS)}")
        spec = ENCODERS[name]
        self.name, self.device = name, torch.device(device)
        self.dim, self.input_size, self.fp16 = spec["dim"], spec["input"], spec["fp16"]
        model, self._fwd = spec["load"](self.device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if self.fp16 and self.device.type == "cuda":
            model = model.half()
        self.model = model.to(self.device)
        mean, std = spec["norm"]
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)

    def preprocess(self, rgb):
        """uint8 (B, H, W, 3) -> 归一化 float32 (B, 3, H, W)，与 v0.2.5 同一段算术。"""
        x = rgb.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        return (x - self.mean) / self.std

    @torch.no_grad()
    def encode(self, rgb):
        x = self.preprocess(rgb)
        if self.fp16 and self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = self._fwd(self.model, x.half())
        else:
            out = self._fwd(self.model, x)
        return out.float()


def load_encoder(name, device):
    return Encoder(name, device)


def encode(enc, rgb):
    return enc.encode(rgb)
