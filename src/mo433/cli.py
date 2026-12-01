"""Command-line entry point: ``python -m mo433 <command>`` (run from the project root).

Heavy libraries are imported inside commands, so ``plan``, ``verify``,
``analyze`` and ``tables`` work without PyTorch, NumPy or Matplotlib.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from mo433 import netguard
from mo433.config import ConfigError, effective_config, load_config
from mo433.ioutil import read_json_or_none, setup_logging
from mo433.paths import resolve_inside

LOG = logging.getLogger("mo433")
EXIT_OK, EXIT_ERROR, EXIT_INCOMPLETE = 0, 1, 4
STAGES = ["prepare", "teacher", "benchmark", "train", "evaluate", "analyze", "export"]
DEFAULT_REPRODUCTION_DIR = "reproduced"


def _ctx(cfg, args, require_lock: bool = False):
    from mo433.pipeline.context import Context

    return Context(cfg, allow_cpu=getattr(args, "allow_cpu", False), require_lock=require_lock)


def _log_to(cfg, name: str) -> None:
    root = resolve_inside(cfg["paths"]["output_root"])
    if (root / "publication_manifest.json").exists():
        # Published compact records are read-only: log next to the derived outputs instead.
        setup_logging(_reproduction_dir(cfg) / "logs" / ("%s.log" % name))
    else:
        setup_logging(root / "logs" / ("%s.log" % name))
    rel_parts = Path(cfg["paths"]["output_root"]).parts
    if cfg["study"].get("synthetic") and rel_parts[:1] == ("smoke",):
        # Mark smoke/ as a disposable synthetic workspace (scripts/smoke_test.sh may recreate it).
        marker = resolve_inside("smoke/.mo433_smoke_dir")
        if not marker.exists():
            marker.touch()


def _records_root(cfg) -> Path:
    return resolve_inside(cfg["paths"]["output_root"])


def _reproduction_dir(cfg) -> Path:
    """Directory for derived outputs (summary.json, CSV tables, figures), kept apart from the record files."""
    return resolve_inside(cfg["paths"].get("reproduction_dir", DEFAULT_REPRODUCTION_DIR))


def _is_compact(root: Path) -> bool:
    return (root / "publication_manifest.json").exists()


def cmd_plan(cfg, args) -> int:
    from mo433 import arch_math
    from mo433.design import describe_matrix

    lock = read_json_or_none(_records_root(cfg) / "locked_config.json")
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

    rows = run_preflight(cfg, args.require_gpu, args.require_assets)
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
    from mo433.bench.benchmark import run_benchmark
    from mo433.pipeline import stages
    from mo433.pipeline.manifest import write_manifest
    from mo433.provenance import write_provenance

    through = args.through or "export"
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
    return _reproduce(cfg, skip_figures=False, stop_after_analysis=(through == "analyze"))


def cmd_evaluate(cfg, args) -> int:
    from mo433.pipeline import stages

    ctx = _ctx(cfg, args, require_lock=True)
    stages.run_evaluation(ctx)
    return EXIT_OK


def _verify_records(cfg) -> dict:
    """Strict completeness/provenance check; compact exports are checked without the omitted binaries."""
    from mo433.pipeline.manifest import verify_study

    root = _records_root(cfg)
    if _is_compact(root):
        from mo433.publication import verify_export

        integrity = verify_export(root)
        res = verify_study(cfg, root, require_real=True, check_files=False)
        res["compact_export"] = integrity
        return res
    return verify_study(cfg, root, require_real=not cfg["study"].get("synthetic"))


def _summary(cfg):
    from mo433.analysis.summary import load_summary_file

    s = load_summary_file(_reproduction_dir(cfg) / "summary.json")
    if s is None:
        raise RuntimeError("no summary.json in %s; run 'analyze' (or 'reproduce') first" % _reproduction_dir(cfg))
    return s


def cmd_analyze(cfg, args) -> int:
    from mo433.analysis.summary import write_analysis

    out = _reproduction_dir(cfg)
    s = write_analysis(cfg, _records_root(cfg), out_dir=out)
    print("summary written to %s (%d label-fraction/draw evaluations per encoder)" % (
        out / "summary.json", len(s.get("label_evaluations") or [])))
    return EXIT_OK


def cmd_tables(cfg, args) -> int:
    from mo433.analysis.export import export_tables

    out = _reproduction_dir(cfg) / "tables"
    written = export_tables(_summary(cfg), out, only=args.only)
    print("CSV tables written to %s: %s" % (out, ", ".join(sorted(written))))
    return EXIT_OK


def cmd_figures(cfg, args) -> int:
    from mo433.analysis.figures import make_figures

    fig_dir = _reproduction_dir(cfg) / "figures"
    man = make_figures(_summary(cfg), cfg, _records_root(cfg), fig_dir, only=args.only)
    print("figures: %s -> %s" % (sorted(k for k in man if not k.startswith("_")), fig_dir))
    return EXIT_OK


def _reproduce(cfg, skip_figures: bool, stop_after_analysis: bool = False) -> int:
    """verify records -> summary.json -> CSV tables -> figures, all under the reproduction directory."""
    from mo433.analysis.export import export_tables
    from mo433.analysis.summary import write_analysis
    from mo433.pipeline.manifest import IncompleteStudyError

    try:
        ver = _verify_records(cfg)
    except IncompleteStudyError as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return EXIT_INCOMPLETE
    out = _reproduction_dir(cfg)
    summary = write_analysis(cfg, _records_root(cfg), out_dir=out)
    if stop_after_analysis:
        return EXIT_OK
    written = export_tables(summary, out / "tables")
    figures = "skipped (--skip-figures)"
    if not skip_figures:
        try:
            import matplotlib  # noqa: F401  (figures import it lazily; fail early with a clear message)
            import numpy  # noqa: F401

            from mo433.analysis.figures import make_figures
        except ImportError as exc:  # pragma: no cover - depends on the environment
            print("ERROR: figures need NumPy and Matplotlib (%s). Install them with scripts/setup_compact.sh "
                  "or rerun with --skip-figures for the CSV tables only." % exc, file=sys.stderr)
            return EXIT_ERROR
        man = make_figures(summary, cfg, _records_root(cfg), out / "figures")
        figures = sorted(k for k in man if not k.startswith("_"))
    print(json.dumps({"verified_runs": ver["n_runs"], "verified_encoders": ver["n_encoders"],
                      "compact_export": "compact_export" in ver, "summary": str(out / "summary.json"),
                      "tables": sorted(written), "figures": figures}, indent=2))
    return EXIT_OK


def cmd_reproduce(cfg, args) -> int:
    return _reproduce(cfg, skip_figures=args.skip_figures)


def cmd_verify(cfg, args) -> int:
    from mo433.pipeline.manifest import IncompleteStudyError

    try:
        res = _verify_records(cfg)
    except IncompleteStudyError as exc:
        print(str(exc))
        return EXIT_INCOMPLETE
    print(json.dumps(res, indent=2))
    return EXIT_OK


def cmd_export_records(cfg, args) -> int:
    """Write a checksummed compact export of a complete real study (refuses synthetic or incomplete trees)."""
    from mo433.pipeline.manifest import IncompleteStudyError
    from mo433.publication import export_results

    try:
        res = export_results(cfg, destination=args.dest)
    except IncompleteStudyError as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return EXIT_INCOMPLETE
    print(json.dumps(res, indent=2))
    return EXIT_OK


def cmd_status(cfg, args) -> int:
    from mo433.pipeline.manifest import write_manifest

    if _is_compact(_records_root(cfg)):  # never write into the published records
        print("%s is a published compact export; checking it with 'verify' instead" % cfg["paths"]["output_root"])
        return cmd_verify(cfg, args)
    man = write_manifest(cfg, _records_root(cfg))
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
    sp = add("preflight", cmd_preflight, "check Python, packages, CUDA, disk and inputs", cpu=False)
    sp.add_argument("--require-gpu", action="store_true")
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
    sp = add("study", cmd_study, "run or resume the whole study, then export CSV tables and figures")
    sp.add_argument("--through", choices=STAGES, default=None)
    sp.add_argument("--stop-after-epochs", type=int, default=None)
    add("evaluate", cmd_evaluate, "features, calibration, probes, clustering, t-SNE, efficiency")
    add("verify", cmd_verify, "strict completeness/provenance check of the record tree (compact exports included)",
        cpu=False)
    add("analyze", cmd_analyze, "summary.json and tidy CSVs from saved records", cpu=False)
    sp = add("tables", cmd_tables, "CSV tables from summary.json", cpu=False)
    sp.add_argument("--only", nargs="*", default=None, help="file names, e.g. paired_differences.csv")
    sp = add("figures", cmd_figures, "figures (PDF) from summary.json and the t-SNE records", cpu=False)
    sp.add_argument("--only", nargs="*", default=None)
    sp = add("reproduce", cmd_reproduce, "verify records, then rebuild summary, CSV tables and figures", cpu=False)
    sp.add_argument("--skip-figures", action="store_true", help="only the pure-Python steps (no NumPy/Matplotlib)")
    sp = add("export-records", cmd_export_records, "checksummed compact export of a complete real study", cpu=False)
    sp.add_argument("--dest", required=True, help="project-relative destination, separate from the output root")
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
