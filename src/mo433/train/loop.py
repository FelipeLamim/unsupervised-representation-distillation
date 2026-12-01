"""Training of rows B (VICReg) and C (distillation) under one matched budget.

Both methods share: initial student weights (per size/seed), optimizer,
learning-rate schedule, weight decay, physical batch, epochs, optimizer steps,
source indices and per-epoch sample order. They differ only where the method
requires it: B uses two views and the lightly VICReg loss on a VICReg
projector; C uses one view (identical to B's first view) and a frozen teacher
target with 1 - mean cosine similarity on a distillation projector.

Resumption restores the last complete epoch; the per-epoch history lives in
the checkpoint, so logs are rewritten from it and observations are never
duplicated.
"""
from __future__ import annotations

import logging
import math
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mo433.config import scientific_subset
from mo433.data.augment import SeededView, build_vicreg_views
from mo433.data.datasets import EpochBatchSampler, UnlabeledViews, epoch_permutation, order_hash, worker_init
from mo433.design import RunSpec, expected_steps_per_epoch
from mo433.ioutil import (append_jsonl, atomic_write_json, hash_obj, now_iso, read_json_or_none, read_jsonl,
                          sha256_file, write_jsonl)
from mo433.models.adapters import adapter_from_cfg
from mo433.models.heads import build_distill_projector, build_vicreg_projector
from mo433.models.student import build_student
from mo433.models.weights import load_object, load_state, save_object, save_state, state_dict_sha256
from mo433.seeding import head_seed

LOG = logging.getLogger("mo433")
TRAIN_CODE_VERSION = 2


class StaleRunError(RuntimeError):
    pass


class TrainingDivergedError(RuntimeError):
    pass


def cosine_lr(base_lr: float, step: int, total_steps: int, final_lr: float = 0.0) -> float:
    """Per-step cosine decay from base_lr (step 0) towards final_lr (step total)."""
    progress = min(max(step / float(max(1, total_steps)), 0.0), 1.0)
    return final_lr + (base_lr - final_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def distillation_loss(student_proj: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
    """1 - mean cosine similarity, computed in float32."""
    return 1.0 - F.cosine_similarity(student_proj.float(), teacher_feat.float(), dim=-1).mean()


def run_spec_record(ctx, run: RunSpec) -> Dict[str, Any]:
    """Identity of a run. Any change makes existing outputs stale."""
    init = ctx.init_state_record(run.size, run.seed)
    rec = {
        "code_version": TRAIN_CODE_VERSION,
        "run": run.to_dict(),
        "science": scientific_subset(ctx.eff),
        "init_state_sha256": init["sha256"],
        "splits_identity": ctx.splits.identity,
        "data_identity": ctx.data_identity(),
        "synthetic": ctx.synthetic,
    }
    if run.method == "C":
        rec["teacher_file_sha256"] = ctx.teacher()[1]["file_sha256"]
    rec["spec_hash"] = hash_obj(rec)
    return rec


def build_head(ctx, method: str, feature_dim: int) -> nn.Module:
    """Training-only head of B or C (architecture only; seeding is done by the caller)."""
    t = ctx.eff["training"]
    if method == "B":
        vic = t["vicreg"]
        return build_vicreg_projector(feature_dim, t["projector_hidden"], vic["projector_output_dim"],
                                      vic["projector_layers"])
    return build_distill_projector(feature_dim, t["projector_hidden"], t["distill"]["projector_output_dim"])


class _Method:
    """Interface: one training step on a collated batch of uint8 views."""

    def __init__(self, ctx, run: RunSpec, student: nn.Module, head: nn.Module, device: torch.device):
        self.ctx = ctx
        self.run = run
        self.student = student
        self.head = head
        self.device = device
        t = ctx.eff["training"]
        self.amp = bool(t["amp"]) and device.type == "cuda"
        self.amp_dtype = torch.float16 if t.get("amp_dtype", "float16") == "float16" else torch.bfloat16
        self.channels_last = bool(t["channels_last"]) and device.type == "cuda"
        self.student_adapter = adapter_from_cfg(ctx.eff["student"]["input"]).to(device)
        self.teacher_seconds = 0.0
        self._events: List[Any] = []

    def _student_in(self, x: torch.Tensor) -> torch.Tensor:
        x = self.student_adapter(x.to(self.device, non_blocking=True))
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp)

    def collect_teacher_time(self) -> float:
        if self.device.type == "cuda" and self._events:
            torch.cuda.synchronize(self.device)
            total = sum(s.elapsed_time(e) for s, e in self._events) / 1000.0
            self._events = []
            self.teacher_seconds += total
            return total
        return 0.0


class VICRegMethod(_Method):
    n_views = 2

    def __init__(self, ctx, run, student, head, device):
        super().__init__(ctx, run, student, head, device)
        from lightly.loss import VICRegLoss

        vic = ctx.eff["training"]["vicreg"]
        # lightly naming: lambda = invariance, mu = variance, nu = covariance.
        self.criterion = VICRegLoss(lambda_param=float(vic["invariance"]), mu_param=float(vic["variance"]),
                                    nu_param=float(vic["covariance"]))

    def step(self, batch) -> Dict[str, torch.Tensor]:
        x0, x1 = self._student_in(batch[0]), self._student_in(batch[1])
        with self.autocast():
            z0 = self.head(self.student(x0))
            z1 = self.head(self.student(x1))
        with torch.autocast(device_type=self.device.type, enabled=False):
            z0f, z1f = z0.float(), z1.float()
            loss = self.criterion(z0f, z1f)
            emb_std = z0f.detach().std(dim=0).mean()
        return {"loss": loss, "emb_std": emb_std}


class DistillMethod(_Method):
    n_views = 1

    def __init__(self, ctx, run, student, head, device):
        super().__init__(ctx, run, student, head, device)
        self.teacher, _ = ctx.teacher()
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher_adapter = adapter_from_cfg(ctx.eff["teacher"]["input"]).to(device)
        self.teacher_amp_dtype = (torch.float16 if ctx.eff["teacher"].get("train_autocast_dtype", "float16") == "float16"
                                  else torch.bfloat16)

    def teacher_targets(self, view_uint8: torch.Tensor) -> torch.Tensor:
        """Teacher sees the same augmented pixels as the student, resized to 224."""
        timing = self.device.type == "cuda"
        if timing:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            t0 = time.perf_counter()
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=self.teacher_amp_dtype, enabled=self.amp):
                target = self.teacher(self.teacher_adapter(view_uint8))
        if timing:
            end.record()
            self._events.append((start, end))
        else:
            self.teacher_seconds += time.perf_counter() - t0
        return target.float()

    def step(self, batch) -> Dict[str, torch.Tensor]:
        view = batch[0].to(self.device, non_blocking=True)
        target = self.teacher_targets(view)
        xs = self._student_in(view)
        with self.autocast():
            s = self.head(self.student(xs))
        with torch.autocast(device_type=self.device.type, enabled=False):
            loss = distillation_loss(s, target)
        return {"loss": loss, "cos": (1.0 - loss.detach())}


def optimizer_applied_steps(optimizer: torch.optim.Optimizer) -> int:
    """Number of optimizer updates actually applied (AdamW's per-parameter step counter)."""
    for group in optimizer.param_groups:
        for p in group["params"]:
            st = optimizer.state.get(p)
            if st and "step" in st:
                return int(st["step"])
            return 0
    return 0


def apply_update(loss, optimizer, scaler, max_retries=16):
    """Apply exactly one update from one forward pass, retrying scaled backward.

    A rejected FP16 gradient does not consume a scheduled batch. Reusing the
    forward graph preserves the views and updates BatchNorm buffers only once.
    GradScaler reduces its scale after an overflow; AdamW and the LR schedule
    advance only after a finite update. Retries are recorded separately.
    """
    retries = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        before = scaler.get_scale()
        scaler.scale(loss).backward(retain_graph=scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= before:
            return retries
        retries += 1
        if retries > max_retries:
            raise TrainingDivergedError("non-finite gradients after %d retries" % retries)


def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _seeded_module(builder, seed: int):
    """Build a module on the CPU with a dedicated seed; the global CPU RNG state is restored."""
    state = torch.get_rng_state()
    try:
        torch.default_generator.manual_seed(int(seed))
        return builder()
    finally:
        torch.set_rng_state(state)


def _verify_final(run_dir: Path, complete: Dict[str, Any]) -> bool:
    p = run_dir / "final_backbone.pt"
    if not p.exists():
        return False
    try:
        return state_dict_sha256(load_state(p)) == complete.get("backbone_sha256")
    except Exception:  # corrupted file
        return False


def train_run(ctx, run: RunSpec, stop_after_epochs: Optional[int] = None) -> Dict[str, Any]:
    """Train (or resume, or skip if verified complete) one B/C run."""
    device = ctx.device
    run_dir = ctx.layout.run_dir(run.run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    spec = run_spec_record(ctx, run)
    complete = read_json_or_none(run_dir / "complete.json")
    old_spec = read_json_or_none(run_dir / "spec.json")
    if old_spec is not None and old_spec.get("spec_hash") != spec["spec_hash"]:
        # v1 runs with zero skipped updates are numerically unaffected: keep
        # their original records and hashes, never relabel them as v2 runs.
        previous = dict(spec, code_version=1)
        previous.pop("spec_hash")
        if (old_spec.get("spec_hash") == hash_obj(previous) and complete is not None
                and complete.get("optimizer_steps_skipped") == 0
                and _verify_final(run_dir, complete)):
            LOG.info("[%s] verified legacy run with no skipped updates; reusing", run.run_id)
            return complete
        raise StaleRunError("run %s exists with a different specification (config, data, init or teacher changed). "
                            "Use a fresh output root instead of mixing outputs." % run.run_id)
    if complete is not None and complete.get("spec_hash") == spec["spec_hash"] and _verify_final(run_dir, complete):
        LOG.info("[%s] complete and verified; skipping", run.run_id)
        return complete
    atomic_write_json(run_dir / "spec.json", spec)

    t = ctx.eff["training"]
    epochs = int(t["epochs"])
    batch_size = int(t["batch_size"])
    steps_per_epoch = expected_steps_per_epoch(run.n_images, batch_size, True)
    total_steps = epochs * steps_per_epoch
    pool = ctx.splits.pool(run.n_images)

    attempt = {"attempt_started": now_iso(), "run_id": run.run_id}
    attempt_t0 = time.time()

    student = build_student(ctx.eff["student"], run.size)
    init_state = load_state(ctx.init_state_path(run.size, run.seed))
    init_sha = state_dict_sha256(init_state)
    if init_sha != spec["init_state_sha256"]:
        raise RuntimeError("initial state file for %s/%d does not match its registry hash" % (run.size, run.seed))
    student.load_state_dict(init_state, strict=True)
    student = student.to(device)
    if bool(t["channels_last"]) and device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)

    hseed = head_seed(run.method, run.size, run.seed, run.amount)
    head = _seeded_module(lambda: build_head(ctx, run.method, student.feature_dim), hseed).to(device)
    method_cls = VICRegMethod if run.method == "B" else DistillMethod
    method = method_cls(ctx, run, student, head, device)
    params = list(student.parameters()) + list(head.parameters())
    opt_cfg = t["optimizer"]
    optimizer = torch.optim.AdamW(params, lr=float(opt_cfg["lr"]), weight_decay=float(opt_cfg["weight_decay"]),
                                  betas=tuple(float(b) for b in opt_cfg["betas"]), eps=float(opt_cfg["eps"]))
    scaler = _make_scaler(method.amp and method.amp_dtype == torch.float16)

    history: List[Dict[str, Any]] = []
    global_step = 0
    ckpt_path = run_dir / "checkpoint_last.pt"
    if ckpt_path.exists():
        ckpt = load_object(ckpt_path)
        if ckpt.get("spec_hash") != spec["spec_hash"]:
            raise StaleRunError("checkpoint of %s belongs to another specification" % run.run_id)
        student.load_state_dict(ckpt["student"], strict=True)
        head.load_state_dict(ckpt["head"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        history = list(ckpt["history"])
        global_step = int(ckpt["global_step"])
        method.teacher_seconds = float(ckpt.get("teacher_seconds", 0.0))
        LOG.info("[%s] resuming after epoch %d/%d", run.run_id, len(history), epochs)
        attempt["resumed_from_epoch"] = len(history)
    write_jsonl(run_dir / "epochs.jsonl", history)  # drop any record not backed by the checkpoint
    start_epoch = len(history)
    if global_step != start_epoch * steps_per_epoch:
        raise RuntimeError("checkpoint step count inconsistent with its epoch history")

    views = [SeededView(v) for v in build_vicreg_views(int(ctx.eff["data"]["image_size"]))][: method.n_views]
    dataset = UnlabeledViews(ctx.images("unlabeled"), pool, views, run.seed)
    end_epoch = epochs if stop_after_epochs is None else min(epochs, start_epoch + int(stop_after_epochs))
    nw = int(t["num_workers"])
    loader = None
    if end_epoch > start_epoch:
        sampler = EpochBatchSampler(run.n_images, batch_size, run.seed, start_epoch, end_epoch)
        loader = torch.utils.data.DataLoader(
            dataset, batch_sampler=sampler, num_workers=nw, pin_memory=bool(t["pin_memory"]) and device.type == "cuda",
            persistent_workers=nw > 0, prefetch_factor=int(t["prefetch_factor"]) if nw > 0 else None,
            worker_init_fn=worker_init if nw > 0 else None)

    student.train()
    head.train()
    base_lr = float(opt_cfg["lr"])
    final_lr = float(t["scheduler"].get("final_lr", 0.0))
    status = "running"
    it = None
    try:
        it = iter(loader) if loader is not None else None
        for epoch in range(start_epoch, end_epoch):
            perm = epoch_permutation(run.seed, run.n_images, epoch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            ep_t0 = time.perf_counter()
            data_wait = 0.0
            # Accumulate on the device; synchronize once per epoch (no per-step .item()).
            loss_sum = torch.zeros((), device=device)
            aux_sum = torch.zeros((), device=device)
            first_loss = last_loss = None
            overflow_retries = 0
            applied_before = optimizer_applied_steps(optimizer)
            teacher_before = method.teacher_seconds
            for s in range(steps_per_epoch):
                lr = cosine_lr(base_lr, global_step, total_steps, final_lr)
                for g in optimizer.param_groups:
                    g["lr"] = lr
                w0 = time.perf_counter()
                batch = next(it)
                data_wait += time.perf_counter() - w0
                if batch[0].shape[0] != batch_size:
                    raise RuntimeError("unexpected batch size %d" % batch[0].shape[0])
                out = method.step(batch)
                loss = out["loss"]
                overflow_retries += apply_update(loss, optimizer, scaler)
                ld = loss.detach()
                if s == 0:
                    first_loss = ld.clone()
                last_loss = ld
                loss_sum += ld
                aux = out.get("emb_std", out.get("cos"))
                if aux is not None:
                    aux_sum += aux.detach()
                global_step += 1
            method.collect_teacher_time()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - ep_t0
            loss_mean = float(loss_sum) / steps_per_epoch
            if not math.isfinite(loss_mean):
                raise TrainingDivergedError("non-finite loss in epoch %d (checkpoint of epoch %d kept)" % (epoch, epoch - 1))
            applied = optimizer_applied_steps(optimizer) - applied_before
            skipped = steps_per_epoch - applied
            rec = {
                "epoch": epoch, "steps": steps_per_epoch, "images": steps_per_epoch * batch_size,
                "loss_mean": loss_mean, "loss_first": float(first_loss), "loss_last": float(last_loss),
                ("emb_std_mean" if run.method == "B" else "cosine_mean"): float(aux_sum) / steps_per_epoch,
                "lr_end": cosine_lr(base_lr, global_step, total_steps, final_lr),
                "elapsed_s": elapsed, "data_wait_s": data_wait,
                "teacher_forward_s": method.teacher_seconds - teacher_before,
                "optimizer_steps_applied": applied, "optimizer_steps_skipped": skipped,
                "overflow_retries": overflow_retries,
                "order_sha256": order_hash(perm), "global_step": global_step,
                "peak_mem_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
                "grad_scale": float(scaler.get_scale()) if scaler.is_enabled() else 1.0,
                "finished": now_iso(),
            }
            if applied != steps_per_epoch:
                raise TrainingDivergedError("scheduled batches and applied updates differ")
            history.append(rec)
            save_object({"spec_hash": spec["spec_hash"], "history": history, "global_step": global_step,
                         "student": student.state_dict(), "head": head.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                         "teacher_seconds": method.teacher_seconds}, ckpt_path)
            write_jsonl(run_dir / "epochs.jsonl", history)
            LOG.info("[%s] epoch %d/%d loss=%.4f %.1fs (data wait %.1fs, teacher %.1fs)", run.run_id, epoch + 1,
                     epochs, rec["loss_mean"], elapsed, data_wait, rec["teacher_forward_s"])
        status = "complete" if len(history) == epochs else "paused"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except BaseException as exc:
        status = "failed"
        attempt["error"] = "%s: %s" % (type(exc).__name__, exc)
        attempt["traceback_tail"] = traceback.format_exc().splitlines()[-6:]
        raise
    finally:
        attempt["status"] = status
        attempt["epochs_completed"] = len(history)
        attempt["attempt_seconds"] = time.time() - attempt_t0
        attempt["attempt_finished"] = now_iso()
        append_jsonl(run_dir / "attempts.jsonl", [attempt])
        del it
        del loader

    if status != "complete":
        return {"run_id": run.run_id, "status": status, "epochs_completed": len(history)}

    backbone_sha = save_state(student.state_dict(), run_dir / "final_backbone.pt")
    head_sha = save_state(head.state_dict(), run_dir / "final_head.pt")
    backbone_file_sha = sha256_file(run_dir / "final_backbone.pt")
    attempts = read_jsonl(run_dir / "attempts.jsonl")
    train_seconds = sum(float(r["elapsed_s"]) for r in history)
    attempt_seconds = sum(float(a.get("attempt_seconds", 0.0)) for a in attempts)
    complete = {
        "run_id": run.run_id, "status": "complete", "spec_hash": spec["spec_hash"], "run": run.to_dict(),
        "method": run.method, "size": run.size, "seed": run.seed, "amount": run.amount, "n_images": run.n_images,
        "epochs": epochs, "steps_per_epoch": steps_per_epoch, "total_steps": global_step,
        "optimizer_steps_applied": sum(int(r["optimizer_steps_applied"]) for r in history),
        "optimizer_steps_skipped": sum(int(r["optimizer_steps_skipped"]) for r in history),
        "overflow_retries": sum(int(r.get("overflow_retries", 0)) for r in history),
        "images_seen": sum(int(r["images"]) for r in history),
        "views_per_image": method.n_views, "physical_batch": batch_size, "effective_batch": batch_size,
        "gradient_accumulation": 1, "tail_policy": "drop_last (%d images dropped per epoch)" % (run.n_images % batch_size),
        "train_seconds": train_seconds, "gpu_hours": train_seconds / 3600.0 if device.type == "cuda" else 0.0,
        "teacher_forward_seconds": method.teacher_seconds,
        "teacher_forward_gpu_hours": method.teacher_seconds / 3600.0 if device.type == "cuda" else 0.0,
        "attempt_seconds_total": attempt_seconds, "n_attempts": len(attempts),
        "overhead_seconds_outside_epochs": max(0.0, attempt_seconds - train_seconds),
        "final_loss": history[-1]["loss_mean"], "order_sha256": [r["order_sha256"] for r in history],
        "init_state_sha256": init_sha, "backbone_sha256": backbone_sha, "head_sha256": head_sha,
        "backbone_file_sha256": backbone_file_sha, "optimizer": dict(opt_cfg), "scheduler": dict(t["scheduler"]),
        "device": ctx.device_info(), "amp": method.amp, "synthetic": ctx.synthetic, "finished": now_iso(),
    }
    atomic_write_json(run_dir / "complete.json", complete)
    try:
        ckpt_path.replace(run_dir / "final_train_state.pt")
    except OSError:
        pass
    LOG.info("[%s] complete: %d steps, %.2f min", run.run_id, global_step, train_seconds / 60.0)
    return complete
