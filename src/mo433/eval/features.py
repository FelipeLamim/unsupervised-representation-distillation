"""The single feature-extraction implementation used for A, B, C and D.

Deterministic pipeline: raw STL-10 image -> InputAdapter (resize, center
crop, normalize with the model's own input size and statistics) -> frozen
encoder in eval() under no_grad, float32. BatchNorm uses running statistics
(for A these are the default initial values; no calibration pass).

Features are cached per (encoder, split) together with a full identity record
(weights hash, adapter, split indices, precision, code version). A cache file
is reused only if its identity matches exactly and its own hash verifies.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch

from mo433.data.datasets import EvalImages
from mo433.design import EncoderSpec
from mo433.ioutil import atomic_write_json, hash_obj, now_iso, read_json_or_none, sha256_file
from mo433.models.adapters import adapter_from_cfg
from mo433.models.student import build_student
from mo433.models.weights import load_state, state_dict_sha256

LOG = logging.getLogger("mo433")
FEATURE_CODE_VERSION = 1


def load_encoder(ctx, enc: EncoderSpec) -> Tuple[torch.nn.Module, Any, Dict[str, Any]]:
    """Return (frozen eval-mode model on device, adapter, identity dict)."""
    device = ctx.device
    if enc.row == "D":
        model, info = ctx.teacher()
        adapter = adapter_from_cfg(ctx.eff["teacher"]["input"])
        ident = {"kind": "teacher", "weights_sha256": info["state_sha256"], "file_sha256": info["file_sha256"],
                 "arch": info["arch"], "pooling": info["pooling"]}
    else:
        model = build_student(ctx.eff["student"], enc.size)
        if enc.row == "A":
            rec = ctx.init_state_record(enc.size, int(enc.seed))
            state = load_state(ctx.init_state_path(enc.size, int(enc.seed)))
            expected = rec["sha256"]
            source = "initial state (no training, default BatchNorm running statistics)"
        else:
            complete = read_json_or_none(ctx.layout.run_dir(enc.run_id) / "complete.json")
            if complete is None or complete.get("status") != "complete":
                raise RuntimeError("run %s is not complete; cannot extract features" % enc.run_id)
            state = load_state(ctx.layout.run_dir(enc.run_id) / "final_backbone.pt")
            expected = complete["backbone_sha256"]
            source = "final backbone of run %s (training heads stripped)" % enc.run_id
        sha = state_dict_sha256(state)
        if sha != expected:
            raise RuntimeError("weights of %s do not match their recorded hash" % enc.encoder_id)
        model.load_state_dict(state, strict=True)
        adapter = adapter_from_cfg(ctx.eff["student"]["input"])
        ident = {"kind": "student", "size": enc.size, "widths": list(ctx.eff["student"]["sizes"][enc.size]),
                 "weights_sha256": sha, "source": source}
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    adapter = adapter.to(device)
    ident["adapter"] = adapter.describe()
    return model, adapter, ident


@torch.no_grad()
def extract(model: torch.nn.Module, adapter: Any, dataset: EvalImages, device: torch.device, batch_size: int,
            num_workers: int, channels_last: bool) -> Tuple[np.ndarray, np.ndarray]:
    """The one extraction function: deterministic, eval mode, float32, no gradients."""
    was_training = model.training
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(batch_size), shuffle=False, drop_last=False,
                                         num_workers=int(num_workers), pin_memory=device.type == "cuda")
    feats, ids = [], []
    for x, sid in loader:
        x = adapter(x.to(device, non_blocking=True))
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        f = model(x)
        feats.append(f.float().cpu().numpy())
        ids.append(sid.numpy().astype(np.int64))
    if was_training:  # pragma: no cover - callers pass frozen models
        model.train()
    return np.concatenate(feats).astype(np.float32), np.concatenate(ids)


def feature_identity(ctx, enc: EncoderSpec, split: str, model_ident: Dict[str, Any]) -> Dict[str, Any]:
    e = ctx.eff["evaluation"]
    return {
        "code_version": FEATURE_CODE_VERSION,
        "encoder_id": enc.encoder_id,
        "model": model_ident,
        "split": split,
        "split_file_sha256": ctx.data_identity()["files"][{"train": "train_X.bin", "test": "test_X.bin"}[split]],
        "n_images": ctx.counts()[split],
        "precision": e["feature_precision"],
        "batch_size": int(e["feature_batch_size"]),
        "synthetic": ctx.synthetic,
    }


def get_features(ctx, enc: EncoderSpec, split: str, model_bundle=None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Cached features for (encoder, split); recomputed if the identity changed."""
    ctx.layout.features.mkdir(parents=True, exist_ok=True)
    npz_path = ctx.layout.features / ("%s__%s.npz" % (enc.encoder_id, split))
    meta_path = npz_path.with_suffix(".json")
    bundle = model_bundle or load_encoder(ctx, enc)
    model, adapter, ident = bundle
    identity = feature_identity(ctx, enc, split, ident)
    key = hash_obj(identity)
    meta = read_json_or_none(meta_path)
    if meta is not None and meta.get("key") == key and npz_path.exists() and sha256_file(npz_path) == meta.get("npz_sha256"):
        with np.load(str(npz_path)) as z:
            return z["features"], z["sample_ids"], meta
    if meta is not None:
        LOG.info("feature cache for %s/%s is stale or corrupt; recomputing", enc.encoder_id, split)
    e = ctx.eff["evaluation"]
    if e["feature_precision"] != "fp32":
        raise ValueError("feature extraction is defined in fp32")
    dataset = EvalImages(ctx.images(split))
    channels_last = enc.row != "D" and bool(ctx.eff["training"]["channels_last"]) and ctx.device.type == "cuda"
    if ctx.device.type == "cuda":
        torch.cuda.synchronize(ctx.device)
    t0 = time.perf_counter()
    feats, ids = extract(model, adapter, dataset, ctx.device, e["feature_batch_size"], e["num_workers"], channels_last)
    if ctx.device.type == "cuda":
        torch.cuda.synchronize(ctx.device)
    seconds = time.perf_counter() - t0
    if not np.array_equal(ids, np.arange(ctx.counts()[split])):
        raise RuntimeError("sample IDs out of order for %s/%s" % (enc.encoder_id, split))
    if not np.all(np.isfinite(feats)):
        raise RuntimeError("non-finite features for %s/%s" % (enc.encoder_id, split))
    tmp = npz_path.with_name("." + npz_path.stem + ".tmp.npz")
    np.savez(str(tmp), features=feats, sample_ids=ids)
    tmp.replace(npz_path)
    meta = {"key": key, "identity": identity, "npz_sha256": sha256_file(npz_path), "shape": list(feats.shape),
            "created": now_iso(), "seconds": seconds, "device": ctx.device.type}
    atomic_write_json(meta_path, meta)
    return feats, ids, meta
