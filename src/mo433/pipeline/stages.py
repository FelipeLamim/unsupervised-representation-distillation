"""Pipeline stages. Each stage is idempotent: it verifies existing outputs by
identity hash and skips them, or (re)computes them when the identity changed.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from mo433.design import SHARED, TEACHER_ENCODER_ID, EncoderSpec, calibration_run_id, encoders, training_matrix
from mo433.ioutil import atomic_write_json, hash_obj, now_iso, read_json_or_none

LOG = logging.getLogger("mo433")


class TeacherCheckFailed(RuntimeError):
    pass


def mark_stage(ctx, name: str, payload: Dict[str, Any]) -> None:
    ctx.layout.stages.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ctx.layout.stages / ("%s.json" % name), dict(payload, stage=name, finished=now_iso()))


# ---------------------------------------------------------------- data preparation
def stage_prepare_data(ctx) -> Dict[str, Any]:
    from mo433.data import splits as sp
    from mo433.data import stl10

    lay = ctx.layout
    dcfg = ctx.cfg["data"]
    official = not ctx.synthetic
    if official and ctx.counts() != stl10.OFFICIAL_COUNTS:
        raise RuntimeError("the real study requires the official STL-10 counts %s" % stl10.OFFICIAL_COUNTS)
    lay.data_checks.mkdir(parents=True, exist_ok=True)
    ver_path = lay.data_checks / "stl10_verification.json"
    report = stl10.verify_files(ctx.stl10_dir, ctx.counts(), bool(dcfg["verify_reference_md5"]), official)
    if not report["ok"]:
        atomic_write_json(ver_path, report)
        raise RuntimeError("STL-10 verification failed: %s" % report["problems"])
    train_imgs = ctx.images("train")
    stats = stl10.orientation_statistics(train_imgs, np.arange(len(train_imgs)))
    report["orientation"] = stats
    report["format"] = "uint8, 3x96x96 per image, channel-major R,G,B, column-major within a channel (transposed on read)"
    if dcfg.get("orientation_heuristics", True) and official:
        if not stats["channel_order_ok"] or not stats["orientation_ok"]:
            atomic_write_json(ver_path, dict(report, ok=False))
            raise RuntimeError("STL-10 orientation/channel heuristics failed: %s. Inspect %s; if the images look "
                               "upright and correctly coloured, set data.orientation_heuristics=false"
                               % (stats, lay.data_checks / "contact_sheet_train.png"))
    try:
        stl10.write_contact_sheet(train_imgs, ctx.labels("train"), lay.data_checks / "contact_sheet_train.png")
    except Exception as exc:  # visual aid only
        LOG.warning("contact sheet not written: %s", exc)
    report["verified"] = now_iso()
    atomic_write_json(ver_path, report)

    existing = read_json_or_none(lay.splits / "splits.json")
    expected = {"unlabeled_permutation_seed": int(dcfg["unlabeled_permutation_seed"]),
                "label_fractions": [float(x) for x in dcfg["label_fractions"]],
                "label_draw_seeds": [int(x) for x in dcfg["label_draw_seeds"]],
                "diagnostic_split_seed": int(dcfg["diagnostic_split_seed"]),
                "diagnostic_eval_fraction": float(dcfg["diagnostic_eval_fraction"]),
                "tsne_subset_seed": int(dcfg["tsne_subset_seed"]), "tsne_per_class": int(dcfg["tsne_per_class"]),
                "n_unlabeled_total": ctx.counts()["unlabeled"]}
    if existing is not None and all(existing.get(k) == v for k, v in expected.items()):
        ctx._splits = None
        _ = ctx.splits  # verifies hashes
        LOG.info("splits present and verified (%s)", existing["identity"][:12])
    else:
        if existing is not None:
            raise RuntimeError("persisted splits differ from the configuration; refusing to overwrite %s" % lay.splits)
        manifest = sp.build_and_save(lay.splits, ctx.cfg, ctx.labels("train"), ctx.labels("test"), ctx.counts()["unlabeled"])
        LOG.info("splits created (%s)", manifest["identity"][:12])
    mark_stage(ctx, "prepare_data", {"splits_identity": ctx.splits.identity, "data": ctx.data_identity()})
    return report


# ---------------------------------------------------------------- initial states
def stage_init_states(ctx) -> Dict[str, Any]:
    from mo433.models.student import make_initial_state
    from mo433.models.weights import load_state, save_state, state_dict_sha256

    lay = ctx.layout
    lay.init_states.mkdir(parents=True, exist_ok=True)
    reg_path = lay.init_states / "registry.json"
    registry = read_json_or_none(reg_path) or {}
    for size in ctx.cfg["student"]["size_order"]:
        for seed in ctx.cfg["seeds"][size]:
            key = "%s_seed%d" % (size, int(seed))
            path = ctx.init_state_path(size, seed)
            state = make_initial_state(ctx.eff["student"], size, int(seed))
            sha = state_dict_sha256(state)
            if key in registry:
                if registry[key]["sha256"] != sha or state_dict_sha256(load_state(path)) != sha:
                    raise RuntimeError("initial state %s differs from its registry; refusing to overwrite" % key)
                continue
            save_state(state, path)
            registry[key] = {"path": path.name, "sha256": sha, "size": size, "seed": int(seed),
                             "n_params": int(sum(v.numel() for k, v in state.items() if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))))}
    atomic_write_json(reg_path, registry)
    mark_stage(ctx, "init_states", {"registry_sha256": hash_obj(registry)})
    return registry


# ---------------------------------------------------------------- per-encoder evaluation
def encoder_spec(ctx, encoder_id: str) -> EncoderSpec:
    for e in all_encoders(ctx):
        if e.encoder_id == encoder_id:
            return e
    raise KeyError(encoder_id)


def all_encoders(ctx) -> List[EncoderSpec]:
    return encoders(ctx.cfg, ctx.eff["amount_counts"])


def encoder_features(ctx, enc: EncoderSpec):
    from mo433.eval.features import get_features, load_encoder

    bundle = load_encoder(ctx, enc)
    tr, tr_ids, tr_meta = get_features(ctx, enc, "train", bundle)
    te, te_ids, te_meta = get_features(ctx, enc, "test", bundle)
    return {"train": tr, "test": te, "train_meta": tr_meta, "test_meta": te_meta}


def stage_diagnostics(ctx, enc: EncoderSpec, feats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from mo433.eval.diagnostics import collapse_diagnostics

    feats = feats or encoder_features(ctx, enc)
    out = ctx.layout.diagnostics / ("%s.json" % enc.encoder_id)
    ident = {"train_key": feats["train_meta"]["key"], "splits": ctx.splits.identity,
             "cfg": {k: ctx.eff["evaluation"][k] for k in ("diagnostics", "kmeans", "knn")}}
    key = hash_obj(ident)
    old = read_json_or_none(out)
    if old is not None and old.get("key") == key:
        return old
    fit_idx, eval_idx = ctx.splits.diag()
    res = collapse_diagnostics(feats["train"], ctx.labels("train"), fit_idx, eval_idx, ctx.eff["evaluation"],
                               int(ctx.cfg["data"]["num_classes"]))
    rec = dict(res, key=key, identity=ident, encoder=enc.to_dict(), created=now_iso())
    atomic_write_json(out, rec)
    LOG.info("diagnostics %s: kNN=%.3f std_ratio=%.3f NMI=%.3f passed=%s", enc.encoder_id, res["knn_accuracy"],
             res["coordinate_sd"]["std_ratio"], res["kmeans_train"]["nmi"], res["passed"])
    return rec


def _probe_identity(ctx, feats, kind: str, hyper: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    from mo433.eval.probes import PROBE_CODE_VERSION

    e = ctx.eff["evaluation"]
    return {"code_version": PROBE_CODE_VERSION, "kind": kind, "train_key": feats["train_meta"]["key"],
            "test_key": feats["test_meta"]["key"], "splits": ctx.splits.identity, "hyper": hyper,
            "cfg": {k: e[k] for k in ("knn", "linear_svm", "rbf_svm")}}


def stage_probes(ctx, enc: EncoderSpec, kind: str, feats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """kind='knn' needs no hyperparameters; kind='svm' waits for the calibration file."""
    from mo433.eval.probes import evaluate, limit_threads

    hyper = None
    probes = ["knn"]
    if kind == "svm":
        cal = read_json_or_none(ctx.layout.calibration_file)
        if cal is None:
            raise RuntimeError("SVM probes wait for the single calibration run (%s)" % calibration_run_id(ctx.cfg))
        hyper = cal["chosen"]
        probes = ["linear_svm", "rbf_svm"]
    feats = feats or encoder_features(ctx, enc)
    out = ctx.layout.probes / ("%s__%s.json" % (enc.encoder_id, kind))
    ident = _probe_identity(ctx, feats, kind, hyper)
    key = hash_obj(ident)
    old = read_json_or_none(out)
    if old is not None and old.get("key") == key:
        return old
    t0 = time.perf_counter()
    with limit_threads(int(ctx.eff["evaluation"]["blas_threads"])):
        rows = evaluate(feats["train"], ctx.labels("train"), feats["test"], ctx.labels("test"),
                        ctx.splits.evaluations(), probes, hyper or {}, ctx.eff["evaluation"])
    rec = {"key": key, "identity": ident, "encoder": enc.to_dict(), "rows": rows, "seconds": time.perf_counter() - t0,
           "created": now_iso()}
    ctx.layout.probes.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, rec)
    return rec


def stage_calibrate(ctx) -> Dict[str, Any]:
    from mo433.eval.calibrate import calibrate
    from mo433.eval.probes import limit_threads

    rid = calibration_run_id(ctx.cfg)
    enc = encoder_spec(ctx, rid)
    feats = encoder_features(ctx, enc)
    ident = {"train_key": feats["train_meta"]["key"], "cfg": ctx.eff["evaluation"]["svm_calibration"],
             "probe_cfg": {k: ctx.eff["evaluation"][k] for k in ("linear_svm", "rbf_svm")}}
    key = hash_obj(ident)
    old = read_json_or_none(ctx.layout.calibration_file)
    if old is not None:
        if old.get("key") != key:
            raise RuntimeError("existing SVM calibration belongs to another encoder/config; refusing to recalibrate")
        return old
    idx = ctx.splits.label_draw(1.0, ctx.splits.manifest["label_draw_seeds"][0])
    t0 = time.perf_counter()
    with limit_threads(int(ctx.eff["evaluation"]["blas_threads"])):
        res = calibrate(feats["train"][idx], ctx.labels("train")[idx], ctx.eff["evaluation"])
    rec = dict(res, key=key, identity=ident, encoder_id=rid, seconds=time.perf_counter() - t0, created=now_iso())
    ctx.layout.results.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ctx.layout.calibration_file, rec)
    LOG.info("SVM hyperparameters fixed from %s: %s", rid, rec["chosen"])
    return rec


def stage_clustering(ctx, enc: EncoderSpec, feats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from mo433.eval.diagnostics import kmeans_scores

    feats = feats or encoder_features(ctx, enc)
    out = ctx.layout.clustering / ("%s.json" % enc.encoder_id)
    ident = {"train_key": feats["train_meta"]["key"], "test_key": feats["test_meta"]["key"],
             "kmeans": ctx.eff["evaluation"]["kmeans"]}
    key = hash_obj(ident)
    old = read_json_or_none(out)
    if old is not None and old.get("key") == key:
        return old
    res = kmeans_scores(feats["train"], feats["test"], ctx.labels("test"), ctx.eff["evaluation"]["kmeans"])
    rec = dict(res, key=key, identity=ident, encoder=enc.to_dict(), created=now_iso(),
               preprocessing="L2 normalize; StandardScaler fitted on the encoder's labeled-train features; k-means on test")
    ctx.layout.clustering.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, rec)
    return rec


def display_encoders(ctx) -> Dict[str, List[EncoderSpec]]:
    """A/B/C/D panels per size: representative seed, main data setting."""
    seed = int(ctx.eff["evaluation"]["display_seed"])
    setting = ctx.cfg["report"]["main_setting"]
    by_id = {e.encoder_id: e for e in all_encoders(ctx)}
    from mo433.design import encoder_id_A, run_id

    out = {}
    for size in ctx.cfg["student"]["size_order"]:
        out[size] = [by_id[encoder_id_A(size, seed)], by_id[run_id(setting, size, "B", seed)],
                     by_id[run_id(setting, size, "C", seed)], by_id[TEACHER_ENCODER_ID]]
    return out


def stage_tsne(ctx) -> Dict[str, Any]:
    from mo433.eval.diagnostics import tsne_embedding

    ctx.layout.tsne.mkdir(parents=True, exist_ok=True)
    subset = ctx.splits.tsne_subset()
    done = {}
    for size, encs in display_encoders(ctx).items():
        for enc in encs:
            if enc.encoder_id in done:
                continue
            feats = encoder_features(ctx, enc)
            out = ctx.layout.tsne / ("%s.npz" % enc.encoder_id)
            meta_p = ctx.layout.tsne / ("%s.json" % enc.encoder_id)
            ident = {"train_key": feats["train_meta"]["key"], "test_key": feats["test_meta"]["key"],
                     "subset": hash_obj([int(i) for i in subset]), "tsne": ctx.eff["evaluation"]["tsne"]}
            key = hash_obj(ident)
            meta = read_json_or_none(meta_p)
            if not (meta is not None and meta.get("key") == key and out.exists()):
                emb = tsne_embedding(feats["train"], feats["test"][subset], ctx.eff["evaluation"]["tsne"])
                np.savez(str(out), embedding=emb, sample_ids=subset, labels=ctx.labels("test")[subset])
                atomic_write_json(meta_p, {"key": key, "identity": ident, "encoder": enc.to_dict(), "created": now_iso()})
            done[enc.encoder_id] = key
    mark_stage(ctx, "tsne", {"encoders": done})
    return done


# ---------------------------------------------------------------- teacher gate
def stage_teacher_check(ctx) -> Dict[str, Any]:
    lay = ctx.layout
    lay.teacher_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model, info = ctx.teacher()
    ident_path = lay.teacher_dir / "teacher_identity.json"
    recorded = read_json_or_none(ident_path)
    if recorded is None:
        atomic_write_json(ident_path, dict(info, first_verified=now_iso()))
    enc = EncoderSpec(TEACHER_ENCODER_ID, "D", "teacher", None, SHARED)
    feats = encoder_features(ctx, enc)
    diag = stage_diagnostics(ctx, enc, feats)
    rec = {"teacher": info, "diagnostics_passed": diag["passed"], "diagnostics": diag["checks"],
           "knn_accuracy": diag["knn_accuracy"], "seconds": time.perf_counter() - t0}
    if not diag["passed"]:
        atomic_write_json(lay.teacher_dir / "teacher_check_FAILED.json", rec)
        raise TeacherCheckFailed("teacher sanity check failed (%s). Check weights, preprocessing and pooling before "
                                 "spending compute on distillation." % diag["checks"])
    atomic_write_json(lay.teacher_dir / "teacher_check.json", rec)
    mark_stage(ctx, "teacher_check", {"teacher_file_sha256": info["file_sha256"], "passed": True})
    return rec


# ---------------------------------------------------------------- efficiency
def stage_efficiency(ctx) -> Dict[str, Any]:
    import torch

    from mo433.eval.efficiency import count_macs, count_params, measure_latency
    from mo433.models.student import build_student
    from mo433.train.loop import build_head

    device = ctx.device
    e = ctx.eff["evaluation"]["latency"]
    ident = {"student": ctx.eff["student"], "teacher": ctx.eff["teacher"]["arch"], "latency": e,
             "device": ctx.device_info().get("name"), "heads": {k: ctx.eff["training"][k] for k in ("projector_hidden", "vicreg", "distill")}}
    key = hash_obj(ident)
    old = read_json_or_none(ctx.layout.efficiency_file)
    if old is not None and old.get("key") == key:
        return old
    models = {}
    for size in ctx.cfg["student"]["size_order"]:
        m = build_student(ctx.eff["student"], size).to(device).eval()
        heads = {"B_vicreg_projector": count_params(build_head(ctx, "B", m.feature_dim)),
                 "C_distill_projector": count_params(build_head(ctx, "C", m.feature_dim))}
        models[size] = (m, int(ctx.eff["student"]["input"]["size"]), heads, True)
    teacher, _ = ctx.teacher()
    models["teacher"] = (teacher, int(ctx.eff["teacher"]["input"]["size"]), {}, False)
    out = {}
    for name, (m, size_px, heads, is_cnn) in models.items():
        cl = is_cnn and device.type == "cuda" and bool(ctx.eff["training"]["channels_last"])
        if cl:
            m = m.to(memory_format=torch.channels_last)
        lat = {p: measure_latency(m, size_px, device, p, e["warmup"], e["iters"], cl) for p in e["precisions"]}
        out[name] = {"params": count_params(m), "feature_dim": int(m.feature_dim), "input_size": size_px,
                     "macs": count_macs(m, size_px, device), "latency": lat, "train_only_heads_params": heads}
    ratio = out["teacher"]["params"] / float(out["large"]["params"])
    min_ratio = float(ctx.cfg["student"]["min_teacher_to_large_param_ratio"])
    rec = {"key": key, "identity": ident, "models": out, "teacher_to_large_param_ratio": ratio,
           "teacher_clearly_larger": ratio >= min_ratio, "device": ctx.device_info(), "created": now_iso(),
           "convention": "1 MAC = one multiply-accumulate in conv/linear/attention matmuls; FLOPs = 2 x MACs; "
                         "norms, activations, softmax and pooling excluded; per image at the model's input size"}
    if not rec["teacher_clearly_larger"] and not ctx.synthetic:
        raise RuntimeError("teacher is not clearly larger than the large student (ratio %.2f)" % ratio)
    ctx.layout.results.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ctx.layout.efficiency_file, rec)
    return rec


# ---------------------------------------------------------------- the whole study
def evaluate_encoder_basic(ctx, enc: EncoderSpec) -> None:
    feats = encoder_features(ctx, enc)
    stage_diagnostics(ctx, enc, feats)
    stage_probes(ctx, enc, "knn", feats)


def run_training_and_eval(ctx, stop_after_epochs: Optional[int] = None) -> None:
    from mo433.train.loop import train_run

    cal_id = calibration_run_id(ctx.cfg)
    for enc in all_encoders(ctx):
        if enc.row == "A":
            evaluate_encoder_basic(ctx, enc)
    for run in training_matrix(ctx.cfg, ctx.eff["amount_counts"]):
        res = train_run(ctx, run, stop_after_epochs=stop_after_epochs)
        if res.get("status") != "complete":
            LOG.info("run %s paused after %d epochs", run.run_id, res.get("epochs_completed", 0))
            return
        enc = encoder_spec(ctx, run.run_id)
        evaluate_encoder_basic(ctx, enc)
        if run.run_id == cal_id:
            stage_calibrate(ctx)


def run_evaluation(ctx) -> None:
    stage_calibrate(ctx)
    for enc in all_encoders(ctx):
        feats = encoder_features(ctx, enc)
        stage_diagnostics(ctx, enc, feats)
        stage_probes(ctx, enc, "knn", feats)
        stage_probes(ctx, enc, "svm", feats)
        stage_clustering(ctx, enc, feats)
    stage_tsne(ctx)
    stage_efficiency(ctx)
    mark_stage(ctx, "evaluation", {"n_encoders": len(all_encoders(ctx))})
