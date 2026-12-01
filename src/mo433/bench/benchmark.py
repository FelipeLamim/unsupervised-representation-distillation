"""Hardware benchmark and configuration lock (run once on the target GPU).

Measures, with warm-up: (i) the augmented data loader alone (B: two views,
C: one view), (ii) B training steps per student size, (iii) the frozen
teacher forward at 224 px, (iv) end-to-end C (and B) steps per size; plus
memory trials to pick one common physical batch that fits the most
expensive case. The planner then projects the 20 trainings plus evaluation
and walks the configured reduction ladder if needed. The selected
decisions are written to ``locked_config.json`` and reused on resume.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List

import torch

from mo433.bench import planner
from mo433.config import amount_counts, default_decisions, effective_config
from mo433.data.augment import SeededView, build_vicreg_views
from mo433.data.datasets import EpochBatchSampler, UnlabeledViews, worker_init
from mo433.design import RunSpec, training_matrix
from mo433.ioutil import atomic_write_json, hash_obj, now_iso, read_json_or_none
from mo433.models.adapters import adapter_from_cfg
from mo433.models.student import build_student

LOG = logging.getLogger("mo433")


class _BenchCtx:
    """Context view with a modified effective config (for trials at other settings)."""

    def __init__(self, ctx, eff):
        self._ctx = ctx
        self.eff = eff

    def __getattr__(self, name):
        return getattr(self._ctx, name)


def _method(ctx, eff, method: str, size: str, device):
    from mo433.train.loop import DistillMethod, VICRegMethod, _make_scaler, build_head

    bctx = _BenchCtx(ctx, eff)
    student = build_student(eff["student"], size).to(device)
    if bool(eff["training"]["channels_last"]) and device.type == "cuda":
        student = student.to(memory_format=torch.channels_last)
    head = build_head(bctx, method, student.feature_dim).to(device)
    run = RunSpec("bench_%s_%s" % (method, size), "full", 0, size, method, 0, 0)
    m = (VICRegMethod if method == "B" else DistillMethod)(bctx, run, student, head, device)
    opt_cfg = eff["training"]["optimizer"]
    opt = torch.optim.AdamW(list(student.parameters()) + list(head.parameters()), lr=float(opt_cfg["lr"]),
                            weight_decay=float(opt_cfg["weight_decay"]))
    scaler = _make_scaler(m.amp and m.amp_dtype == torch.float16)
    student.train()
    head.train()
    return m, opt, scaler


def _train_step(m, opt, scaler, batch) -> None:
    out = m.step(batch)
    opt.zero_grad(set_to_none=True)
    scaler.scale(out["loss"]).backward()
    scaler.step(opt)
    scaler.update()


def _synthetic_batch(n_views: int, batch: int, size: int) -> List[torch.Tensor]:
    return [torch.randint(0, 256, (batch, 3, size, size), dtype=torch.uint8) for _ in range(n_views)]


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_trials(ctx, eff, device, candidates: List[int], steps: int) -> Dict[int, Dict[str, Dict[str, Any]]]:
    img = int(eff["data"]["image_size"])
    out: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for b in candidates:
        out[b] = {}
        for method in ("B", "C"):
            for size in eff["student"]["size_order"]:
                key = "%s_%s" % (method, size)
                rec: Dict[str, Any] = {"ok": False}
                try:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    m, opt, scaler = _method(ctx, eff, method, size, device)
                    batch = _synthetic_batch(m.n_views, b, img)
                    for _ in range(int(steps)):
                        _train_step(m, opt, scaler, batch)
                    _sync(device)
                    rec = {"ok": True, "peak_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0}
                except RuntimeError as exc:  # CUDA OOM is a RuntimeError subclass
                    if "out of memory" not in str(exc).lower():
                        raise
                    rec = {"ok": False, "error": "out of memory"}
                finally:
                    m = opt = scaler = batch = None
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                out[b][key] = rec
                LOG.info("memory trial batch=%d %s: %s", b, key, rec)
    return out


def _loader(ctx, eff, n_views: int, batch: int, workers: int, n_images: int):
    views = [SeededView(v) for v in build_vicreg_views(int(eff["data"]["image_size"]))][:n_views]
    pool = ctx.splits.pool(n_images)
    ds = UnlabeledViews(ctx.images("unlabeled"), pool, views, train_seed=0)
    sampler = EpochBatchSampler(n_images, batch, 0, 0, 1000)
    t = eff["training"]
    return torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=workers,
                                       pin_memory=bool(t["pin_memory"]) and ctx.device.type == "cuda",
                                       persistent_workers=False, prefetch_factor=int(t["prefetch_factor"]) if workers > 0 else None,
                                       worker_init_fn=worker_init if workers > 0 else None)


def time_loader(ctx, eff, n_views: int, batch: int, workers: int, warm: int, timed: int) -> Dict[str, Any]:
    n_images = min(int(eff["amount_counts"]["full"]), len(ctx.splits.pool(int(eff["amount_counts"]["full"]))))
    it = iter(_loader(ctx, eff, n_views, batch, workers, n_images))
    for _ in range(warm):
        next(it)
    t0 = time.perf_counter()
    for _ in range(timed):
        next(it)
    dt = time.perf_counter() - t0
    del it
    return {"views": n_views, "workers": workers, "batch": batch, "images_per_s": timed * batch / dt,
            "seconds_per_batch": dt / timed}


def time_compute(ctx, eff, method: str, size: str, batch: int, warm: int, timed: int, device) -> Dict[str, Any]:
    m, opt, scaler = _method(ctx, eff, method, size, device)
    data = [x.pin_memory() if device.type == "cuda" else x for x in _synthetic_batch(m.n_views, batch, int(eff["data"]["image_size"]))]
    for _ in range(warm):
        _train_step(m, opt, scaler, data)
    _sync(device)
    m.collect_teacher_time()
    m.teacher_seconds = 0.0
    t0 = time.perf_counter()
    for _ in range(timed):
        _train_step(m, opt, scaler, data)
    _sync(device)
    dt = time.perf_counter() - t0
    m.collect_teacher_time()
    return {"method": method, "size": size, "batch": batch, "seconds_per_step": dt / timed,
            "images_per_s": timed * batch / dt, "teacher_share": (m.teacher_seconds / dt) if method == "C" else 0.0}


def time_end_to_end(ctx, eff, method: str, size: str, batch: int, workers: int, warm: int, timed: int, device) -> Dict[str, Any]:
    m, opt, scaler = _method(ctx, eff, method, size, device)
    n_images = int(eff["amount_counts"]["full"])
    it = iter(_loader(ctx, eff, m.n_views, batch, workers, n_images))
    for _ in range(warm):
        _train_step(m, opt, scaler, next(it))
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(timed):
        _train_step(m, opt, scaler, next(it))
    _sync(device)
    dt = time.perf_counter() - t0
    del it
    return {"method": method, "size": size, "batch": batch, "workers": workers, "seconds_per_step": dt / timed,
            "images_per_s": timed * batch / dt}


def time_teacher(ctx, eff, batch: int, warm: int, timed: int, device) -> Dict[str, Any]:
    teacher, _ = ctx.teacher()
    adapter = adapter_from_cfg(eff["teacher"]["input"]).to(device)
    x = torch.randint(0, 256, (batch, 3, int(eff["data"]["image_size"]), int(eff["data"]["image_size"])),
                      dtype=torch.uint8, device=device)
    amp = device.type == "cuda" and bool(eff["training"]["amp"])
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        for _ in range(warm):
            teacher(adapter(x))
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(timed):
            teacher(adapter(x))
        _sync(device)
    dt = time.perf_counter() - t0
    return {"batch": batch, "input": int(eff["teacher"]["input"]["size"]), "precision": "fp16 autocast" if amp else "fp32",
            "images_per_s": timed * batch / dt}


def time_extraction(ctx, eff, size: str, device, warm: int = 3, timed: int = 10) -> float:
    """Images/s of fp32 eval-mode forward at the evaluation batch size."""
    bs = int(eff["evaluation"]["feature_batch_size"])
    if size == "teacher":
        model, _ = ctx.teacher()
        adapter = adapter_from_cfg(eff["teacher"]["input"]).to(device)
    else:
        model = build_student(eff["student"], size).to(device).eval()
        adapter = adapter_from_cfg(eff["student"]["input"]).to(device)
    x = torch.randint(0, 256, (bs, 3, int(eff["data"]["image_size"]), int(eff["data"]["image_size"])),
                      dtype=torch.uint8, device=device)
    with torch.no_grad():
        for _ in range(warm):
            model(adapter(x))
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(timed):
            model(adapter(x))
        _sync(device)
    return timed * bs / (time.perf_counter() - t0)


def run_benchmark(ctx, force: bool = False) -> Dict[str, Any]:
    lay = ctx.layout
    existing = read_json_or_none(lay.lock_file)
    if existing is not None and not force:
        LOG.info("configuration already locked (%s); reusing it", lay.lock_file)
        return existing
    device = ctx.device
    cfg = ctx.cfg
    b = cfg["benchmark"]
    t0 = time.perf_counter()
    base = effective_config(cfg)
    target_batch = int(cfg["training"]["target_batch_size"])
    candidates = [int(x) for x in cfg["training"]["batch_candidates"] if int(x) <= target_batch]
    candidates = sorted(set(candidates), reverse=True)
    total_bytes = int(torch.cuda.get_device_properties(device).total_memory) if device.type == "cuda" else 1 << 62
    trials = memory_trials(ctx, base, device, candidates, int(b["memory_trial_steps"]))
    batch = planner.largest_common_batch(trials, float(b["memory_safety_fraction"]), total_bytes)
    if batch is None or batch < int(cfg["training"]["min_physical_batch"]):
        raise RuntimeError("no candidate batch fits every case in GPU memory: %s" % trials)

    warm, timed = int(b["warmup_steps"]), int(b["timed_steps"])
    lw, lt = int(b["loader_warmup_batches"]), int(b["loader_timed_batches"])
    nw0 = int(cfg["training"]["num_workers"])
    cpu = os.cpu_count() or 2
    worker_options = sorted(set([max(1, nw0 // 2), nw0, max(1, min(cpu - 1, 2 * nw0))]))
    eff = effective_config(cfg, dict(default_decisions(cfg), batch_size=batch))
    loader_trials = [time_loader(ctx, eff, 2, batch, w, lw, lt) for w in worker_options]
    best_workers = max(loader_trials, key=lambda r: r["images_per_s"])["workers"]
    loader_c = time_loader(ctx, eff, 1, batch, best_workers, lw, lt)
    eff = effective_config(cfg, dict(default_decisions(cfg), batch_size=batch, num_workers=best_workers))

    timings: Dict[int, Dict[str, Any]] = {}

    def bench_resolution(res: int) -> Dict[str, Any]:
        if res in timings:
            return timings[res]
        e = effective_config(cfg, dict(default_decisions(cfg), batch_size=batch, num_workers=best_workers,
                                       student_input_size=res))
        rec: Dict[str, Any] = {"compute": {}, "end_to_end": {}, "extraction_images_per_s": {}}
        for size in e["student"]["size_order"]:
            for method in ("B", "C"):
                key = "%s_%s" % (method, size)
                rec["compute"][key] = time_compute(ctx, e, method, size, batch, warm, timed, device)
                rec["end_to_end"][key] = time_end_to_end(ctx, e, method, size, batch, best_workers, warm, timed, device)
            rec["extraction_images_per_s"][size] = time_extraction(ctx, e, size, device)
        rec["extraction_images_per_s"]["teacher"] = time_extraction(ctx, e, "teacher", device)
        timings[res] = rec
        return rec

    teacher_fwd = time_teacher(ctx, eff, batch, warm, timed, device)
    bench_resolution(int(cfg["student"]["input"]["size"]))
    counts = ctx.counts()
    n_eval_images = counts["train"] + counts["test"]
    n_student_encoders = {s: 0 for s in cfg["student"]["size_order"]}
    run_dicts = [r.to_dict() for r in training_matrix(cfg, amount_counts(cfg, int(cfg["data"]["main_unlabeled_count"])))]
    for s in cfg["student"]["size_order"]:
        n_student_encoders[s] = len(cfg["seeds"][s]) + sum(1 for r in run_dicts if r["size"] == s)

    def estimate(cand: Dict[str, int]) -> Dict[str, Any]:
        rec = bench_resolution(int(cand["student_input_size"]))
        step_seconds = {k: v["seconds_per_step"] for k, v in rec["end_to_end"].items()}
        eval_sec = sum(n_student_encoders[s] * n_eval_images / rec["extraction_images_per_s"][s] for s in n_student_encoders)
        eval_sec += n_eval_images / rec["extraction_images_per_s"]["teacher"]
        eval_hours = float(b["eval_overhead_factor"]) * eval_sec / 3600.0
        return planner.projected_hours(cand, step_seconds, run_dicts, batch, float(cfg["data"]["half_fraction"]), eval_hours)

    lad = planner.ladder([int(x) for x in cfg["data"]["unlabeled_count_ladder"]],
                         [int(x) for x in cfg["training"]["epoch_ladder"]],
                         [int(x) for x in cfg["student"]["input_size_ladder"]])
    plan = planner.choose(lad, estimate, float(b["planning_target_gpu_hours"]))
    chosen = plan["chosen"]["candidate"]
    decisions = dict(chosen, batch_size=batch, num_workers=best_workers)
    elapsed = time.perf_counter() - t0
    bench = {
        "created": now_iso(), "device": ctx.device_info(), "precision": {"train_autocast": "float16" if device.type == "cuda" else "fp32",
                                                                          "losses": "float32", "features": "float32"},
        "memory_trials": {str(k): v for k, v in trials.items()}, "chosen_batch": batch,
        "loader": {"B_two_views": loader_trials, "C_one_view": loader_c, "chosen_workers": best_workers},
        "teacher_forward": teacher_fwd, "timings_by_resolution": {str(k): v for k, v in timings.items()},
        "plan": plan, "benchmark_seconds": elapsed, "synthetic": ctx.synthetic,
        "note": "projected GPU-hours are estimates from short timed runs",
    }
    lay.benchmark.mkdir(parents=True, exist_ok=True)
    atomic_write_json(lay.benchmark / "benchmark.json", bench)
    lock = {"created": now_iso(), "decisions": decisions, "benchmark_sha256": hash_obj(bench),
            "projected_total_gpu_hours": plan["chosen"]["total_hours"], "target_gpu_hours": plan["target_hours"],
            "fits_target": bool(plan["chosen"].get("fits", False)), "note": plan["chosen"].get("note", ""),
            "synthetic": ctx.synthetic, "physical_batch": batch, "effective_batch": batch, "gradient_accumulation": 1}
    atomic_write_json(lay.lock_file, lock)
    LOG.info("locked configuration: %s (projected %.2f GPU-h, target %.1f)", decisions, lock["projected_total_gpu_hours"],
             lock["target_gpu_hours"])
    return lock
