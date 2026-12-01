"""Local implementation of the original DINO ViT-S/16 backbone (no hub, no head).

Parameter names follow the original DINO ``vision_transformer.py`` so that the
public file ``dino_deitsmall16_pretrain.pth`` loads with ``strict=True``. The
output is the CLS token after the final LayerNorm (384 components).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if hasattr(F, "scaled_dot_product_attention"):
            out = F.scaled_dot_product_attention(q, k, v)  # default scale = head_dim ** -0.5
        else:  # pragma: no cover - torch < 2.0
            attn = (q @ k.transpose(-2, -1)) * self.scale
            out = attn.softmax(dim=-1) @ v
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, qkv_bias: bool, eps: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = Attention(dim, num_heads, qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 384,
                 depth: int = 12, num_heads: int = 6, mlp_ratio: float = 4.0, qkv_bias: bool = True,
                 ln_eps: float = 1e-6):
        super().__init__()
        self.img_size = int(img_size)
        self.embed_dim = int(embed_dim)
        self.feature_dim = int(embed_dim)
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qkv_bias, ln_eps) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=ln_eps)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            raise ValueError("teacher expects %d x %d inputs, got %s" % (self.img_size, self.img_size, tuple(x.shape)))
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]


def build_vit(arch: Dict[str, Any]) -> VisionTransformer:
    return VisionTransformer(img_size=arch["img_size"], patch_size=arch["patch_size"], in_chans=arch.get("in_chans", 3),
                             embed_dim=arch["embed_dim"], depth=arch["depth"], num_heads=arch["num_heads"],
                             mlp_ratio=arch["mlp_ratio"], qkv_bias=arch["qkv_bias"], ln_eps=arch["ln_eps"])


class TeacherLoadError(RuntimeError):
    pass


def load_teacher(weights: Path, teacher_cfg: Dict[str, Any]) -> Tuple[VisionTransformer, Dict[str, Any]]:
    """Strictly load the backbone file; refuse anything that is not exactly it.

    Checks: plain tensor state dict (``weights_only``), identical key set,
    identical shapes, strict load, expected parameter count, optional pinned
    SHA-256. The model is returned frozen, in eval mode.
    """
    from mo433.ioutil import sha256_file
    from mo433.models.weights import state_dict_sha256

    weights = Path(weights)
    if not weights.is_file():
        raise TeacherLoadError("teacher weights not found: %s (run scripts/fetch_assets.sh or place the file)" % weights)
    file_sha = sha256_file(weights)
    pinned = teacher_cfg.get("expected_sha256")
    if pinned and pinned.lower() != file_sha:
        raise TeacherLoadError("teacher SHA-256 %s does not match the pinned %s" % (file_sha, pinned))
    try:
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - torch without weights_only
        raise TeacherLoadError("this torch version cannot load weights safely (weights_only); use torch>=2.0")
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise TeacherLoadError("expected a plain backbone state dict (dino_deitsmall16_pretrain.pth), "
                               "got a wrapped or full training checkpoint; refusing to substitute")
    model = build_vit(teacher_cfg["arch"])
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise TeacherLoadError("teacher key mismatch: missing=%s unexpected=%s" % (missing[:8], unexpected[:8]))
    bad_shapes = [(k, tuple(state[k].shape), tuple(v.shape)) for k, v in expected.items() if tuple(state[k].shape) != tuple(v.shape)]
    if bad_shapes:
        raise TeacherLoadError("teacher shape mismatch: %s" % bad_shapes[:8])
    model.load_state_dict(state, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    exp_params = teacher_cfg.get("expected_param_count")
    if exp_params is not None and int(exp_params) != n_params:
        raise TeacherLoadError("teacher has %d parameters, expected %d" % (n_params, int(exp_params)))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    info = {
        "file": weights.name,
        "file_sha256": file_sha,
        "state_sha256": state_dict_sha256(state),
        "n_keys": len(state),
        "n_params": int(n_params),
        "feature_dim": model.feature_dim,
        "arch": dict(teacher_cfg["arch"]),
        "pooling": teacher_cfg.get("pooling"),
        "source_url": teacher_cfg.get("source_url"),
        "pinned_sha256": pinned,
    }
    return model, info
