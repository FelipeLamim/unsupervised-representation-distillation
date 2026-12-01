"""Figures for the paper (matplotlib, PDF), generated from saved results only."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from mo433.ioutil import atomic_write_json, now_iso, sha256_file
from mo433.pipeline.layout import Layout

COLORS = {"A": "#7f7f7f", "B": "#1f77b4", "C": "#d62728", "D": "#2ca02c"}
LABELS = {"A": "A — Aleatório", "B": "B — VICReg", "C": "C — Destilado", "D": "D — Professor"}
SIZE_PT = {"small": "Aluno pequeno", "large": "Aluno grande"}
FIGURES = ["label_efficiency_full", "label_efficiency_half", "tsne_small", "tsne_large", "gap_vs_params", "training_loss"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 9, "pdf.fonttype": 42,
                         "savefig.bbox": "tight"})
    return plt


def fkey(f: float) -> str:
    return repr(float(f))


def label_efficiency(summary: Dict[str, Any], setting: str, out: Path) -> None:
    plt = _plt()
    fr = sorted({float(e["fraction"]) for e in summary["label_evaluations"]})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True, layout="constrained")
    acc = summary["accuracy"][setting]
    for ax, size in zip(axes, ("small", "large")):
        for row in ("A", "B", "C", "D"):
            sz = "teacher" if row == "D" else size
            ys, es = [], []
            for f in fr:
                r = acc[row][sz]["linear_svm"][fkey(f)]
                ys.append(100 * r["mean"])
                spread = r["sd_seed"] if row != "D" else r["within_seed_draw_sd"]
                es.append(0.0 if spread is None else 100 * spread)
            ax.errorbar([100 * f for f in fr], ys, yerr=es, marker="o", ms=3, capsize=2, lw=1.2,
                        color=COLORS[row], label=LABELS[row], linestyle="--" if row == "D" else "-")
        ax.set_xscale("log")
        ax.set_xticks([100 * f for f in fr])
        ax.set_xticklabels(["%g%%" % (100 * f) for f in fr])
        ax.set_xlabel("Fração de rótulos")
        ax.set_title(SIZE_PT[size])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Acurácia da SVM linear (%)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(str(out), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def tsne_panel(layout: Layout, panels: List[Dict[str, Any]], size: str, out: Path) -> None:
    import numpy as np

    plt = _plt()
    from matplotlib.lines import Line2D
    classes = ["Avião", "Pássaro", "Carro", "Gato", "Cervo", "Cachorro", "Cavalo", "Macaco", "Navio", "Caminhão"]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.4), layout="constrained")
    cmap = plt.get_cmap("tab10")
    reference_labels = reference_ids = None
    for ax, p in zip(axes, panels):
        with np.load(str(layout.tsne / ("%s.npz" % p["encoder_id"])), allow_pickle=False) as z:
            emb, lab, ids = z["embedding"], z["labels"], z["sample_ids"]
        if reference_labels is None:
            reference_labels, reference_ids = lab, ids
        elif not (np.array_equal(reference_labels, lab) and np.array_equal(reference_ids, ids)):
            raise ValueError("t-SNE panels must use identical sample order and class labels")
        ax.scatter(emb[:, 0], emb[:, 1], c=lab, cmap=cmap, s=2.5, linewidths=0, vmin=0, vmax=9)
        ax.set_title(p["title"], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [Line2D([], [], color=cmap(i), marker="o", linestyle="", markersize=4, label=c)
               for i, c in enumerate(classes)]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False,
               fontsize=8, columnspacing=1.3, handletextpad=.4)
    fig.savefig(str(out), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def gap_vs_params(summary: Dict[str, Any], out: Path) -> None:
    plt = _plt()
    fr = sorted({float(e["fraction"]) for e in summary["label_evaluations"]})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True, layout="constrained")
    markers = ["o", "s", "^", "D"]
    for ax, setting in zip(axes, ("half", "full")):
        for i, f in enumerate(fr):
            pts = [g for g in summary["gap_vs_params"] if g["setting"] == setting and abs(g["fraction"] - f) < 1e-12]
            pts.sort(key=lambda g: g["params"])
            xs = [g["params"] / 1e6 for g in pts]
            ys = [100 * g["mean_gap"] for g in pts]
            es = [0.0 if g["sd_gap"] is None else 100 * g["sd_gap"] for g in pts]
            ax.errorbar(xs, ys, yerr=es, marker=markers[i % 4], ms=4, capsize=2, lw=1, label="%g%% rótulos" % (100 * f))
            for g in pts:
                ax.scatter([g["params"] / 1e6] * len(g["seed_gaps"]), [100 * v for v in g["seed_gaps"].values()],
                           s=6, color="k", alpha=0.35, zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log")
        from matplotlib.ticker import NullLocator
        xs = sorted({g["params"] / 1e6 for g in summary["gap_vs_params"]})
        ax.set_xticks(xs, [f"{v:.2f}".replace(".", ",") for v in xs])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(xs[0] / 1.15, xs[-1] * 1.15)
        ax.set_xlabel("Parâmetros do aluno (milhões)")
        ax.set_title("%s dos dados não rotulados" % ("50%" if setting == "half" else "100%"))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("C − B, SVM linear (pp)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(str(out), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def training_loss(summary: Dict[str, Any], out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained")
    for ax, method in zip(axes, ("B", "C")):
        for rid, t in sorted(summary["training"].items()):
            if t["method"] != method:
                continue
            style = "-" if t["amount"] == "full" else ":"
            color = "#1f77b4" if t["size"] == "small" else "#ff7f0e"
            ax.plot(range(1, len(t["loss_curve"]) + 1), t["loss_curve"], style, color=color, lw=0.9, alpha=0.8)
        ax.set_title("Perda de treino de %s (%s)" % (method, "VICReg" if method == "B" else "1 − cos"))
        ax.set_xlabel("Época")
        ax.grid(alpha=0.3)
    axes[0].plot([], [], "-", color="#1f77b4", label="pequeno, 100%")
    axes[0].plot([], [], ":", color="#1f77b4", label="pequeno, 50%")
    axes[0].plot([], [], "-", color="#ff7f0e", label="grande, 100%")
    axes[0].plot([], [], ":", color="#ff7f0e", label="grande, 50%")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(str(out), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def make_figures(summary: Dict[str, Any], cfg: Dict[str, Any], root: Path, fig_dir: Path,
                 only: Optional[List[str]] = None) -> Dict[str, Any]:
    from mo433.design import TEACHER_ENCODER_ID, encoder_id_A, run_id

    lay = Layout(root)
    fig_dir.mkdir(parents=True, exist_ok=True)
    wanted = only or FIGURES
    seed = int(cfg["evaluation"]["display_seed"])
    setting = cfg["report"]["main_setting"]
    made = {}
    for name in wanted:
        out = fig_dir / ("fig_%s.pdf" % name)
        if name.startswith("label_efficiency_"):
            label_efficiency(summary, name.split("_")[-1], out)
        elif name.startswith("tsne_"):
            size = name.split("_")[-1]
            panels = [{"encoder_id": encoder_id_A(size, seed), "title": LABELS["A"]},
                      {"encoder_id": run_id(setting, size, "B", seed), "title": LABELS["B"]},
                      {"encoder_id": run_id(setting, size, "C", seed), "title": LABELS["C"]},
                      {"encoder_id": TEACHER_ENCODER_ID, "title": LABELS["D"]}]
            tsne_panel(lay, panels, size, out)
        elif name == "gap_vs_params":
            gap_vs_params(summary, out)
        elif name == "training_loss":
            training_loss(summary, out)
        else:
            raise ValueError("unknown figure %s" % name)
        made[name] = {"file": out.name, "sha256": sha256_file(out)}
    manifest_path = fig_dir / "figures_manifest.json"
    from mo433.ioutil import read_json_or_none

    manifest = read_json_or_none(manifest_path) or {}
    manifest.update(made)
    manifest["_created"] = now_iso()
    manifest["_synthetic"] = bool(summary.get("synthetic"))
    atomic_write_json(manifest_path, manifest)
    return manifest
