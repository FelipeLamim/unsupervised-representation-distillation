"""Command-line entry point: ``python -m mo433 <command>`` (run from the project root).

Heavy libraries are imported inside commands, so ``plan``, ``report --mode
draft`` and ``verify`` work without PyTorch.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import List, Optional

from mo433 import netguard
from mo433.config import ConfigError, effective_config, load_config
from mo433.ioutil import read_json_or_none, setup_logging
from mo433.paths import resolve_inside

LOG = logging.getLogger("mo433")
EXIT_OK, EXIT_ERROR, EXIT_METADATA, EXIT_INCOMPLETE = 0, 1, 3, 4
STAGES = ["prepare", "teacher", "benchmark", "train", "evaluate", "analyze", "report"]


def _ctx(cfg, args, require_lock: bool = False):
    from mo433.pipeline.context import Context

    return Context(cfg, allow_cpu=getattr(args, "allow_cpu", False), require_lock=require_lock)


def _log_to(cfg, name: str) -> None:
    from pathlib import Path

    root = resolve_inside(cfg["paths"]["output_root"])
    setup_logging(root / "logs" / ("%s.log" % name))
    rel_parts = Path(cfg["paths"]["output_root"]).parts
    if cfg["study"].get("synthetic") and rel_parts[:1] == ("smoke",):
        # Mark smoke/ as a disposable synthetic workspace (scripts/smoke_test.sh may recreate it).
        marker = resolve_inside("smoke/.mo433_smoke_dir")
        if not marker.exists():
            marker.touch()


def cmd_plan(cfg, args) -> int:
    from mo433 import arch_math
    from mo433.design import describe_matrix

    lock = read_json_or_none(resolve_inside(cfg["paths"]["output_root"]) / "locked_config.json")
    eff = effective_config(cfg, lock["decisions"] if lock else None)
    print("Configuration: %s (%s)" % (", ".join(cfg.get("_source", [])), "locked" if lock else "not yet locked"))
    print("Decisions: %s" % json.dumps(eff["decisions"], sort_keys=True))
    print("Unlabeled images per amount: %s" % eff["amount_counts"])
    print(describe_matrix(cfg, eff["amount_counts"]))
    for size in cfg["student"]["size_order"]:
        w = cfg["student"]["sizes"][size]
        print("student %-5s widths=%s params=%d MACs@%dpx=%d" % (size, w, arch_math.student_params(w),
                                                               eff["decisions"]["student_input_size"],
                                                               arch_math.student_macs(w, eff["decisions"]["student_input_size"])))
    print("teacher params=%d MACs@%dpx=%d" % (arch_math.vit_params(cfg["teacher"]["arch"]), cfg["teacher"]["arch"]["img_size"],
                                             arch_math.vit_macs(cfg["teacher"]["arch"])))
    return EXIT_OK


def cmd_fetch_assets(cfg, args) -> int:
    from mo433.assets import fetch_assets

    if cfg["study"].get("synthetic"):
        print("synthetic configuration: use 'smoke-setup' instead", file=sys.stderr)
        return EXIT_ERROR
    man = fetch_assets(cfg, only=args.only, allow_download=not args.no_download, keep_tarball=not args.delete_tarball)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("ok", "origin", "sha256")} if isinstance(v, dict) else v
                      for k, v in man.items()}, indent=2))
    return EXIT_OK


def cmd_preflight(cfg, args) -> int:
    from mo433.preflight import format_table, run_preflight

    rows = run_preflight(cfg, args.require_gpu, args.require_tex, args.require_assets)
    text, ok = format_table(rows)
    print(text)
    return EXIT_OK if ok else EXIT_ERROR


def cmd_smoke_setup(cfg, args) -> int:
    from mo433.smoke import make_smoke_inputs

    print(json.dumps(make_smoke_inputs(cfg), indent=2))
    return EXIT_OK


def cmd_prepare(cfg, args) -> int:
    from mo433.pipeline.stages import stage_prepare_data

    rep = stage_prepare_data(_ctx(cfg, args))
    print("STL-10 verified: %s; orientation: %s" % (rep["ok"], rep.get("orientation")))
    return EXIT_OK


def cmd_teacher_check(cfg, args) -> int:
    from mo433.pipeline.stages import stage_teacher_check

    rec = stage_teacher_check(_ctx(cfg, args))
    print(json.dumps({k: rec[k] for k in ("diagnostics_passed", "knn_accuracy", "diagnostics")}, indent=2))
    return EXIT_OK


def cmd_benchmark(cfg, args) -> int:
    from mo433.bench.benchmark import run_benchmark

    lock = run_benchmark(_ctx(cfg, args), force=args.force)
    print(json.dumps(lock, indent=2))
    return EXIT_OK


def cmd_init_states(cfg, args) -> int:
    from mo433.pipeline.stages import stage_init_states

    reg = stage_init_states(_ctx(cfg, args, require_lock=True))
    print("initial states: %d" % len(reg))
    return EXIT_OK


def cmd_train(cfg, args) -> int:
    from mo433.design import training_matrix
    from mo433.train.loop import train_run

    ctx = _ctx(cfg, args, require_lock=True)
    runs = {r.run_id: r for r in training_matrix(cfg, ctx.eff["amount_counts"])}
    if args.run_id not in runs:
        print("unknown run id %s; see 'plan'" % args.run_id, file=sys.stderr)
        return EXIT_ERROR
    res = train_run(ctx, runs[args.run_id], stop_after_epochs=args.stop_after_epochs)
    print(json.dumps({k: res.get(k) for k in ("run_id", "status", "epochs_completed", "total_steps", "gpu_hours")}, indent=2))
    return EXIT_OK


def cmd_study(cfg, args) -> int:
    from mo433.analysis.summary import write_analysis
    from mo433.bench.benchmark import run_benchmark
    from mo433.pipeline import stages
    from mo433.pipeline.manifest import write_manifest
    from mo433.provenance import write_provenance

    through = args.through or "report"
    ctx = _ctx(cfg, args)
    write_provenance(ctx, "study")
    stages.stage_prepare_data(ctx)
    if through == "prepare":
        return EXIT_OK
    stages.stage_teacher_check(ctx)
    if through == "teacher":
        return EXIT_OK
    run_benchmark(ctx)
    if through == "benchmark":
        return EXIT_OK
    ctx = _ctx(cfg, args, require_lock=True)
    write_provenance(ctx, "study-locked")
    stages.stage_init_states(ctx)
    stages.run_training_and_eval(ctx, stop_after_epochs=args.stop_after_epochs)
    man = write_manifest(cfg, ctx.out)
    if man["n_complete"] < man["n_total"]:
        print("trainings complete: %d/%d (paused); rerun the same command to resume" % (man["n_complete"], man["n_total"]))
        return EXIT_OK
    if through == "train":
        return EXIT_OK
    stages.run_evaluation(ctx)
    write_manifest(cfg, ctx.out)
    if through == "evaluate":
        return EXIT_OK
    write_analysis(cfg, ctx.out)
    if through == "analyze":
        return EXIT_OK
    return _report(cfg, "synthetic" if ctx.synthetic else "final", args,
                   out_dir="smoke/report" if ctx.synthetic else None,
                   source_root=cfg["paths"]["output_root"] if ctx.synthetic else None)


def cmd_evaluate(cfg, args) -> int:
    from mo433.pipeline import stages

    ctx = _ctx(cfg, args, require_lock=True)
    stages.run_evaluation(ctx)
    return EXIT_OK


def cmd_analyze(cfg, args) -> int:
    from mo433.analysis.summary import write_analysis

    s = write_analysis(cfg, resolve_inside(cfg["paths"]["output_root"]))
    print("summary written; %d label-fraction/draw evaluations per encoder" % sum(1 for _ in (s.get("label_evaluations") or [])))
    return EXIT_OK


def _summary(cfg):
    from mo433.analysis.summary import load_summary

    s = load_summary(resolve_inside(cfg["paths"]["output_root"]))
    if s is None:
        raise RuntimeError("no summary.json; run 'analyze' first")
    return s


def cmd_figures(cfg, args) -> int:
    from mo433.analysis.figures import make_figures

    root = resolve_inside(cfg["paths"]["output_root"])
    fig_dir = (root / "figures_preview") if cfg["study"].get("synthetic") else resolve_inside(cfg["paths"]["report_dir"]) / "figures"
    man = make_figures(_summary(cfg), cfg, root, fig_dir, only=args.only)
    print("figures: %s -> %s" % (sorted(k for k in man if not k.startswith("_")), fig_dir))
    return EXIT_OK


def cmd_tables(cfg, args) -> int:
    from mo433.ioutil import atomic_write_text
    from mo433.report.tables import all_tables

    out = resolve_inside(cfg["paths"]["output_root"]) / "results" / "tables"
    tabs = all_tables(_summary(cfg))
    for name, tex in sorted(tabs.items()):
        if args.only and name not in args.only:
            continue
        atomic_write_text(out / ("%s.tex" % name), tex)
    print("tables written to %s: %s" % (out, ", ".join(sorted(n for n in tabs if not args.only or n in args.only))))
    return EXIT_OK


def _report(cfg, mode: str, args, out_dir: Optional[str] = None, source_root: Optional[str] = None) -> int:
    from mo433.pipeline.manifest import IncompleteStudyError
    from mo433.report.build import ReportError, build_report

    try:
        res = build_report(cfg, mode, out_dir=out_dir, compile_pdf=not getattr(args, "no_compile", False),
                           source_root=source_root)
    except IncompleteStudyError as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return EXIT_INCOMPLETE
    except ReportError as exc:
        print("REPORT ERROR: %s" % exc, file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps({k: res.get(k) for k in ("mode", "target", "compiled", "final_pdf", "pdf", "compile_skipped",
                                               "submission_ready", "metadata_note")}, indent=2))
    if mode == "final" and res.get("missing_metadata"):
        print("The PDF was built with clearly marked missing cover fields. %s" % res.get("metadata_note"), file=sys.stderr)
        return EXIT_METADATA
    return EXIT_OK


def cmd_report(cfg, args) -> int:
    if args.synthetic_records:
        from mo433.report.synthetic import write_synthetic_outputs

        if args.mode != "synthetic" or not args.out:
            print("--synthetic-records needs --mode synthetic and --out", file=sys.stderr)
            return EXIT_ERROR
        src = resolve_inside(args.out) / "outputs"
        write_synthetic_outputs(cfg, src, args.synthetic_records)
        return _report(cfg, "synthetic", args, out_dir=args.out, source_root=str(src))
    return _report(cfg, args.mode, args, out_dir=args.out, source_root=args.source_root)


def cmd_verify(cfg, args) -> int:
    from mo433.pipeline.manifest import IncompleteStudyError, verify_study

    try:
        res = verify_study(cfg, resolve_inside(cfg["paths"]["output_root"]), require_real=not cfg["study"].get("synthetic"))
    except IncompleteStudyError as exc:
        print(str(exc))
        return EXIT_INCOMPLETE
    print(json.dumps(res, indent=2))
    return EXIT_OK


def cmd_status(cfg, args) -> int:
    from mo433.pipeline.manifest import write_manifest

    man = write_manifest(cfg, resolve_inside(cfg["paths"]["output_root"]))
    print("locked: %s; trainings complete: %d/%d; study complete: %s" % (man["locked"], man["n_complete"], man["n_total"],
                                                                        man["study_complete"]))
    for r in man["runs"]:
        print("  %-22s %s" % (r["run_id"], r["status"]))
    for p in man.get("problems", [])[:15]:
        print("  - %s" % p)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m mo433", description="MO433 distillation study (offline pipeline)")
    p.add_argument("--config", default="configs/study.json", help="project-relative JSON config")
    sub = p.add_subparsers(dest="cmd")

    def add(name, func, help_text, cpu=True):
        sp = sub.add_parser(name, help=help_text)
        sp.set_defaults(func=func)
        if cpu:
            sp.add_argument("--allow-cpu", action="store_true", help="permit CPU (tiny synthetic tests only)")
        return sp

    add("plan", cmd_plan, "print the run matrix and sizes (no PyTorch needed)", cpu=False)
    sp = add("fetch-assets", cmd_fetch_assets, "explicit online step: download/verify STL-10 and teacher weights", cpu=False)
    sp.add_argument("--only", choices=["stl10", "teacher"])
    sp.add_argument("--no-download", action="store_true", help="only verify manually placed files")
    sp.add_argument("--delete-tarball", action="store_true", help="remove the STL-10 tarball after extraction")
    sp = add("preflight", cmd_preflight, "check Python, packages, CUDA, TeX, disk and inputs", cpu=False)
    sp.add_argument("--require-gpu", action="store_true")
    sp.add_argument("--require-tex", action="store_true")
    sp.add_argument("--require-assets", action="store_true")
    add("smoke-setup", cmd_smoke_setup, "create synthetic smoke inputs (synthetic config only)", cpu=False)
    add("prepare-data", cmd_prepare, "verify STL-10 and persist all index sets")
    add("teacher-check", cmd_teacher_check, "load the teacher strictly, extract D features, run the sanity gate")
    sp = add("benchmark", cmd_benchmark, "measure throughput/memory and lock the configuration")
    sp.add_argument("--force", action="store_true", help="re-benchmark even if a lock exists (before any training)")
    add("init-states", cmd_init_states, "save one initial student state per size/seed")
    sp = add("train", cmd_train, "train or resume one run")
    sp.add_argument("--run-id", required=True)
    sp.add_argument("--stop-after-epochs", type=int, default=None, help="pause after N more epochs (resume test)")
    sp = add("study", cmd_study, "run or resume the whole study, then build the paper")
    sp.add_argument("--through", choices=STAGES, default=None)
    sp.add_argument("--stop-after-epochs", type=int, default=None)
    sp.add_argument("--no-compile", action="store_true")
    add("evaluate", cmd_evaluate, "features, calibration, probes, clustering, t-SNE, efficiency")
    add("analyze", cmd_analyze, "tidy metrics and summary.json from saved records", cpu=False)
    sp = add("figures", cmd_figures, "regenerate figures from summary.json", cpu=False)
    sp.add_argument("--only", nargs="*", default=None)
    sp = add("tables", cmd_tables, "regenerate LaTeX tables from summary.json", cpu=False)
    sp.add_argument("--only", nargs="*", default=None)
    sp = add("report", cmd_report, "build the paper (final | draft | synthetic)", cpu=False)
    sp.add_argument("--mode", choices=["final", "draft", "synthetic"], default="final")
    sp.add_argument("--out", default=None, help="output directory for draft/synthetic builds")
    sp.add_argument("--source-root", default=None, help="output tree to render (synthetic mode)")
    sp.add_argument("--synthetic-records", choices=["c_wins", "b_wins", "mixed", "inconclusive"], default=None,
                    help="write fake records into OUT/outputs first (rendering test)")
    sp.add_argument("--no-compile", action="store_true")
    add("verify", cmd_verify, "strict completeness/provenance check of the output tree", cpu=False)
    add("status", cmd_status, "show progress of the 20 trainings", cpu=False)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return EXIT_OK
    if args.cmd != "fetch-assets":
        netguard.enable()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print("CONFIG ERROR: %s" % exc, file=sys.stderr)
        return EXIT_ERROR
    try:
        _log_to(cfg, args.cmd)
        return int(args.func(cfg, args))
    except KeyboardInterrupt:
        print("interrupted; rerun the same command to resume from the last complete epoch", file=sys.stderr)
        return 130
    except Exception as exc:
        LOG.exception("command %s failed", args.cmd)
        print("ERROR (%s): %s" % (type(exc).__name__, exc), file=sys.stderr)
        return EXIT_ERROR
