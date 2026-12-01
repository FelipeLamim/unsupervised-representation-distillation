"""Generate the LaTeX fragments, compile the paper and verify the PDF.

Modes
-----
* ``final``: strict. Verifies the complete 20-run manifest and every required
  record from real CUDA runs, regenerates analysis, figures and fragments in
  ``report/``, compiles with latexmk/BibTeX and checks the PDF.
* ``draft``: methods-only, clearly marked, no result numbers. Built in a
  separate directory so it never overwrites the final fragments.
* ``synthetic``: rendering test from a synthetic output tree, built in a
  separate test directory and watermarked; never used for the paper.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from mo433 import arch_math
from mo433.design import calibration_run_id
from mo433.ioutil import atomic_write_json, atomic_write_text, now_iso, read_json_or_none
from mo433.paths import project_root, resolve_inside
from mo433.report import tables as T
from mo433.report import text_pt as P
from mo433.report.latex import big_int, esc, macro, num
from mo433.report.metadata import describe_missing, load_metadata, metadata_tex

LOG = logging.getLogger("mo433")
STATIC = ["main.tex", "references.bib", "sections"]
EXPECTED_FIGURES = ["fig_label_efficiency_full.pdf", "fig_label_efficiency_half.pdf", "fig_tsne_small.pdf",
                    "fig_tsne_large.pdf", "fig_gap_vs_params.pdf", "fig_training_loss.pdf"]
DRAFT_BOX = ("\\begin{center}\\fbox{\\parbox{0.9\\linewidth}{\\centering\\textbf{RASCUNHO --- SOMENTE MÉTODOS.} "
             "%s}}\\end{center}\n")


class ReportError(RuntimeError):
    pass


# ------------------------------------------------------------------ fragments
def mode_tex(mode: str) -> str:
    draft = mode != "final"
    lines = ["\\newif\\ifdraftreport", "\\draftreport%s" % ("true" if draft else "false"),
             "\\newif\\ifsyntheticreport", "\\syntheticreport%s" % ("true" if mode == "synthetic" else "false"),
             "\\newcommand{\\ReportMode}{%s}" % mode]
    if mode == "draft":
        lines.append("\\newcommand{\\DraftBanner}{RASCUNHO --- SOMENTE MÉTODOS --- SEM RESULTADOS}")
    elif mode == "synthetic":
        lines.append("\\newcommand{\\DraftBanner}{TESTE SINTÉTICO --- NÚMEROS FALSOS --- NÃO USAR}")
    else:
        lines.append("\\newcommand{\\DraftBanner}{}")
    return "\n".join(lines) + "\n"


def config_tex(cfg: Dict[str, Any], decisions: Dict[str, Any], locked: bool) -> str:
    s, t, d, te = cfg["student"], cfg["training"], cfg["data"], cfg["teacher"]
    full = int(decisions["main_unlabeled_count"])
    half = int(round(full * float(d["half_fraction"])))
    res = int(decisions["student_input_size"])
    sp = arch_math.student_spatial(res)
    pc = te["pretraining_cost"]
    ref = float(pc["reference_wall_clock_hours"]) * float(pc["reference_gpus"])
    extrap = ref * float(pc["assumed_released_epochs"]) / float(pc["reference_epochs"])
    m = {
        "ConfigStatus": "selecionada pelo benchmark" if locked else "planejada (antes do benchmark)",
        "NUnlabeledFull": big_int(full), "NUnlabeledHalf": big_int(half),
        "NEpochs": str(int(decisions["epochs"])), "BatchSize": str(int(decisions["batch_size"])),
        "StudentRes": str(res), "TeacherRes": str(int(te["input"]["size"])),
        "SpatialSizes": "$\\to$".join(str(x) for x in sp),
        "LR": num(float(t["optimizer"]["lr"]), 3), "WD": num(float(t["optimizer"]["weight_decay"]), 2),
        "ProjHidden": big_int(t["projector_hidden"]), "VICRegOut": big_int(t["vicreg"]["projector_output_dim"]),
        "SmallWidths": esc(str(list(s["sizes"]["small"]))), "LargeWidths": esc(str(list(s["sizes"]["large"]))),
        "SmallSeeds": ", ".join(str(x) for x in cfg["seeds"]["small"]),
        "LargeSeeds": ", ".join(str(x) for x in cfg["seeds"]["large"]),
        "SmallParams": big_int(arch_math.student_params(s["sizes"]["small"])),
        "LargeParams": big_int(arch_math.student_params(s["sizes"]["large"])),
        "TeacherParams": big_int(arch_math.vit_params(te["arch"])),
        "SmallMACs": num(arch_math.student_macs(s["sizes"]["small"], res) / 1e9, 3),
        "LargeMACs": num(arch_math.student_macs(s["sizes"]["large"], res) / 1e9, 3),
        "TeacherMACs": num(arch_math.vit_macs(te["arch"]) / 1e9, 2),
        "SmallDim": str(s["sizes"]["small"][-1]), "LargeDim": str(s["sizes"]["large"][-1]),
        "TeacherDim": str(te["arch"]["embed_dim"]),
        "PermSeed": str(d["unlabeled_permutation_seed"]), "DiagSeed": str(d["diagnostic_split_seed"]),
        "PlanTarget": num(float(cfg["benchmark"]["planning_target_gpu_hours"]), 0),
        # Plain \texttt with escaped underscores: \url inside a macro body would see pre-tokenized "_".
        "TeacherFile": esc(te["checkpoint_file"]),
        "TeacherURL": "\\texttt{%s}" % esc(te["source_url"]).replace("/", "/\\allowbreak{}"),
        "RefGPUHours": num(ref, 1), "ExtrapGPUHours": num(extrap, 1),
        "RefWallHours": num(float(pc["reference_wall_clock_hours"]), 1), "RefGPUs": str(pc["reference_gpus"]),
        "RefEpochs": str(pc["reference_epochs"]), "AssumedEpochs": str(pc["assumed_released_epochs"]),
        "RefLinear": num(float(pc["reference_linear_top1"]), 1), "RelLinear": num(float(pc["released_checkpoint_linear_top1"]), 1),
        "RelKNN": num(float(pc["released_checkpoint_knn_top1"]), 1),
        "CGrid": ", ".join(num(float(x), 3) for x in cfg["evaluation"]["svm_calibration"]["C_grid"]),
        "GammaGrid": ", ".join(num(float(x), 3) for x in cfg["evaluation"]["svm_calibration"]["gamma_grid"]),
        "CalibRun": esc(calibration_run_id(cfg)), "KMeansInit": str(cfg["evaluation"]["kmeans"]["n_init"]),
        "TSNEPerplexity": num(float(cfg["evaluation"]["tsne"]["perplexity"]), 0),
        "TSNEPerClass": str(d["tsne_per_class"]), "DisplaySeed": str(cfg["evaluation"]["display_seed"]),
        "GridFraction": "%s\\%%" % num(100 * float(cfg["report"]["grid_fraction"]), 0),
    }
    return "% generated configuration macros\n" + "".join(macro(k, v) for k, v in sorted(m.items()))


def _fig(name: str, caption: str, label: str, width: str = "\\linewidth") -> str:
    return ("\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=%s]{%s}\n\\caption{%s}\n\\label{%s}\n"
            "\\end{figure}\n" % (width, name, caption, label))


def final_fragments(summary: Dict[str, Any], cfg: Dict[str, Any], tables: Dict[str, str]) -> Dict[str, str]:
    r = P.results_text(summary, cfg)
    q = P.discussion(summary, cfg)
    frag: Dict[str, str] = {}
    frag["resumo.tex"] = P.resumo(summary, cfg) + "\n"
    frag["experimental.tex"] = (tables["budget"] + tables["benchmark"] + tables["calibration"] +
        "A Tabela~\\ref{tab:orcamento} registra o orçamento, a Tabela~\\ref{tab:benchmark} as medições "
        "de planejamento e a Tabela~\\ref{tab:calibracao} a seleção única dos hiperparâmetros. "
        "A vazão maior do aluno grande em algumas medições e a taxa ponta a ponta de C grande superior "
        "à de lote sintético foram preservadas. As sessões diferem em dados e estado do sistema: "
        "não são componentes aditivos de uma única medição nem demonstram vantagem intrínseca da rede maior. "
        "Não há telemetria suficiente para isolar a causa.\n")
    frag["results.tex"] = (
        "\\subsection{Curva de eficiência de rótulos}\n" +
        _fig("fig_label_efficiency_full.pdf",
             "Curva de eficiência de rótulos (dados não rotulados: 100\\%): acurácia de teste da SVM linear contra a "
             "fração de rótulos em escala log, uma linha por codificador e tamanho. Barras: DP entre sementes de treino "
             "(A, B, C; 3 sementes no pequeno, 2 no grande) ou entre sorteios rotulados (D, sem variância de semente).",
             "fig:eficiencia-rotulos") +
        "A Figura~\\ref{fig:eficiencia-rotulos} e a Tabela~\\ref{tab:acc-full-linear-svm} resumem a acurácia da SVM "
        "linear. %s\n\n" % r["label_efficiency"] + tables["acc_full_linear_svm"] +
        "\\subsection{Comparação pareada C–B}\n" + tables["paired_full"] +
        "A Tabela~\\ref{tab:pareado-full} traz a diferença pareada, o desfecho primário. %s\n\n" % r["paired"] +
        tables["large_seeds"] + "%s A Tabela~\\ref{tab:sementes-grande} mostra esses valores.\n\n" % r["large_seeds"] +
        "\\subsection{Estrutura não supervisionada}\n" + tables["clustering_full"] +
        _fig("fig_tsne_small.pdf", "Projeções t-SNE do subconjunto estratificado fixo de teste (%s imagens por "
             "classe), aluno pequeno, semente %s: A, B, C e D com os mesmos parâmetros e as mesmas amostras; cores = "
             "classes verdadeiras (legenda compartilhada). Perplexidade 30, inicialização PCA, 1.000 iterações; "
             "as distâncias entre painéis não são diretamente comparáveis." % (cfg["data"]["tsne_per_class"], cfg["evaluation"]["display_seed"]), "fig:tsne-pequeno") +
        _fig("fig_tsne_large.pdf", "Projeções t-SNE de %s imagens de teste por classe, aluno grande, semente %s. "
             "A: aleatório; B: VICReg; C: destilado; D: professor. Mesmas amostras, ordem, cores e parâmetros "
             "da Figura~\\ref{fig:tsne-pequeno}; perplexidade 30, inicialização PCA e 1.000 iterações. "
             "A orientação dos mapas não tem significado semântico." % (cfg["data"]["tsne_per_class"],
             cfg["evaluation"]["display_seed"]), "fig:tsne-grande") +
        "%s A Tabela~\\ref{tab:kmeans-full} detalha NMI e ARI, e as Figuras~\\ref{fig:tsne-pequeno} e "
        "\\ref{fig:tsne-grande} mostram as projeções. Os diagnósticos de colapso estão na Tabela~\\ref{tab:diagnosticos}.\n\n"
        % r["clustering"] + tables["diagnostics"] +
        "\\subsection{Eficiência}\n" + tables["efficiency"] + "%s (Tabela~\\ref{tab:eficiencia}).\n" % r["efficiency"].rstrip("."))
    # Keep both comparable t-SNE maps in one float, with independent captions.
    frag["results.tex"] = frag["results.tex"].replace(
        "\\end{figure}\n\\begin{figure}[htbp]\n\\centering\n", "\\medskip\n")
    frag["results.tex"] = frag["results.tex"].replace(
        "\\subsection{Eficiência}", "\\FloatBarrier\n\\subsection{Eficiência}")
    frag["ablation.tex"] = (tables["ablation"] +
        "A Tabela~\\ref{tab:ablacao} mostra a grade 2$\\times$2 e a Figura~\\ref{fig:gap-parametros} todas as frações. "
        "%s\n" % P.ablation_text(summary, cfg) + _fig(
        "fig_gap_vs_params.pdf", "Diferença pareada C$-$B (SVM linear, pp) contra o número de parâmetros do aluno, por "
        "fração de rótulos; à esquerda 50\\% e à direita 100\\% dos dados não rotulados. Barras: DP entre sementes; "
        "pontos pretos: sementes individuais.", "fig:gap-parametros"))
    frag["costs.tex"] = (tables["costs"] + "\\FloatBarrier\nA Tabela~\\ref{tab:custos} resume o custo medido. %s\n" % q["q3"])
    frag["discussion.tex"] = (
        "\\paragraph{1. A destilação supera o treino direto?} %s\n\n" % q["q1"] +
        "\\paragraph{2. Quanto do professor sobrevive à compressão?} %s\n\n" % q["q2"] +
        "\\paragraph{3. O desvio pelo professor compensa?} A Seção~\\ref{sec:custo} separa o custo local "
        "do pré-treino externo. Um professor já disponível pode ser útil; este estudo não demonstra que "
        "seja vantajoso pré-treiná-lo exclusivamente para um único aluno.\n\n" +
        "\\paragraph{4. Diagnósticos não supervisionados e sondas concordam?} %s\n\n" % q["q4"] +
        "\\paragraph{5. Tamanho do aluno e quantidade de dados.} %s\n\n" % q["q5"] +
        "\\paragraph{6. Limites de dados e épocas.} %s\n\n" % q["q6"] +
        "")
    ev = P.difficulties_from_events(summary)
    frag["difficulties.tex"] = ("\\paragraph{Evidências registradas nesta execução.}\n\\begin{itemize}\n%s\n\\end{itemize}\n" % (
        "\n".join("\\item %s" % e for e in ev) if ev else "\\item Nenhum evento anômalo registrado (sem retomadas, "
        "falta de memória, passos pulados ou alertas de diagnóstico).")) + tables.get("overflow", "")
    frag["limitations.tex"] = (
        "O aluno grande tem apenas %d sementes e o pequeno %d; com tão poucas repetições o DP é impreciso. O orçamento "
        "(%s épocas sobre %s imagens) é curto. Os números valem para a GPU usada (%s).\n" % (
            len(cfg["seeds"]["large"]), len(cfg["seeds"]["small"]), summary["decisions"]["epochs"],
            big_int(summary["decisions"]["main_unlabeled_count"]),
            esc(str((summary.get("efficiency") or {}).get("device", {}).get("name", "?")))))
    frag["appendix.tex"] = (
        "\\section{Tabelas suplementares}\\label{sec:apendice}\n"
        "As tabelas a seguir completam os resultados: todas as sondas e frações nas duas quantidades de dados, a "
        "variabilidade entre sorteios e as sementes individuais do aluno grande nas outras sondas (Tabelas~"
        "\\ref{tab:acc-full-knn}--\\ref{tab:sementes-grande-rbf-svm}). A Figura~\\ref{fig:eficiencia-rotulos-half} "
        "traz a curva com metade dos dados e a Figura~\\ref{fig:perdas}, as perdas de treino. "
        "Nas tabelas de acurácia, média e DP são calculados entre sementes após promediar os sorteios; "
        "D é um único checkpoint. As tabelas individuais incluem A uma vez, pois independe dos dados não rotulados.\n\n" +
        tables["acc_full_knn"] + tables["acc_full_rbf_svm"] + tables["acc_half_linear_svm"] + tables["acc_half_knn"] +
        tables["acc_half_rbf_svm"] + tables["paired_half"] + tables["clustering_half"] + tables["drawsd_full"] +
        tables["drawsd_half"] + tables["large_seeds_knn"] + tables["large_seeds_rbf_svm"] +
        _fig("fig_label_efficiency_half.pdf", "Curva de eficiência de rótulos com 50\\% dos dados não rotulados "
             "(mesmas convenções da Figura~\\ref{fig:eficiencia-rotulos}).", "fig:eficiencia-rotulos-half") +
        _fig("fig_training_loss.pdf", "Perda média por época em B (VICReg) e C (destilação). Cada curva é uma execução: cor indica tamanho e estilo indica quantidade de dados não rotulados. As escalas e os objetivos de B/C diferem.",
             "fig:perdas") +
        "")
    # Supplemental tables are compact blocks in reading order, not independent
    # float queues that can strand a single table on an otherwise empty page.
    for key in ("acc_full_knn", "acc_full_rbf_svm", "acc_half_linear_svm", "acc_half_knn",
                "acc_half_rbf_svm", "paired_half", "clustering_half", "drawsd_full",
                "drawsd_half", "large_seeds_knn", "large_seeds_rbf_svm"):
        block = tables[key].replace("\\begin{table}[htbp]", "\\par\\medskip\\noindent\\begin{minipage}{\\linewidth}")
        if key.startswith("acc_") or key.startswith("large_seeds_"):
            lines = block.splitlines()
            for i, line in enumerate(lines):
                if line.startswith("\\caption{"):
                    separator = ". Média" if key.startswith("acc_") else ". Com"
                    lines[i] = line.split(separator)[0] + ".}"
            block = "\n".join(lines) + "\n"
        block = block.replace("\\caption{", "\\captionsetup{hypcap=false}\n\\captionof{table}{").replace("\\end{table}", "\\end{minipage}\\par\\medskip")
        frag["appendix.tex"] = frag["appendix.tex"].replace(tables[key], block)
    frag["conclusion.tex"] = P.conclusion(summary, cfg)
    return frag


def draft_fragments(cfg: Dict[str, Any]) -> Dict[str, str]:
    pending = DRAFT_BOX % "Os resultados serão gerados no WSL a partir das execuções reais."
    return {
        "resumo.tex": pending + "O resumo final é gerado a partir das métricas verificadas.\n",
        "experimental.tex": pending,
        "results.tex": pending,
        "ablation.tex": pending,
        "costs.tex": pending,
        "discussion.tex": pending,
        "difficulties.tex": pending,
        "limitations.tex": "",
        "appendix.tex": "\\section{Tabelas suplementares}\\label{sec:apendice}\n" + pending,
        "conclusion.tex": pending,
    }


# ------------------------------------------------------------------ assembly
def _copy_static(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in STATIC:
        s, d = src / name, dst / name
        if s.is_dir():
            if d.exists():
                shutil.rmtree(str(d))
            shutil.copytree(str(s), str(d))
        else:
            shutil.copy2(str(s), str(d))


def write_generated(target: Path, files: Dict[str, str]) -> None:
    gen = target / "generated"
    tmp = target / ".generated.tmp"
    if tmp.exists():
        shutil.rmtree(str(tmp))
    tmp.mkdir(parents=True)
    for name, text in files.items():
        atomic_write_text(tmp / name, text.rstrip() + "\n")
    if gen.exists():
        shutil.rmtree(str(gen))
    tmp.rename(gen)


def assemble(cfg: Dict[str, Any], mode: str, target: Path, summary: Optional[Dict[str, Any]],
             metadata_path: str) -> Dict[str, Any]:
    src = resolve_inside(cfg["paths"]["report_dir"])
    if target.resolve() != src.resolve():
        _copy_static(src, target)
    data, missing = load_metadata(metadata_path)
    if mode == "final":
        decisions, locked = summary["decisions"], True
        tables = T.all_tables(summary)
        frags = final_fragments(summary, cfg, tables)
    elif mode == "synthetic":
        decisions, locked = summary["decisions"], True
        tables = T.all_tables(summary)
        frags = final_fragments(summary, cfg, tables)
    else:
        from mo433.config import default_decisions

        decisions, locked = default_decisions(cfg), False
        frags = draft_fragments(cfg)
    files = {"mode.tex": mode_tex(mode), "metadata.tex": metadata_tex(data, missing),
             "config.tex": config_tex(cfg, decisions, locked)}
    files.update(frags)
    write_generated(target, files)
    return {"missing_metadata": missing, "metadata": data, "target": str(target)}


# ------------------------------------------------------------------ compile & check
def tex_available() -> bool:
    return all(shutil.which(x) for x in ("latexmk", "pdflatex", "bibtex"))


def compile_tex(target: Path) -> Path:
    if not tex_available():
        raise ReportError("latexmk/pdflatex/bibtex not found; install TeX Live (see scripts/preflight.sh)")
    env = dict(os.environ)
    local = project_root() / ".local_state"
    for var, sub in (("TEXMFVAR", "texmf-var"), ("TEXMFCONFIG", "texmf-config"), ("TEXMFHOME", "texmf-home")):
        env.setdefault(var, str(local / sub))
    build = target / "build"
    build.mkdir(parents=True, exist_ok=True)
    cmd = ["latexmk", "-norc", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
           "-outdir=build", "main.tex"]
    proc = subprocess.run(cmd, cwd=str(target), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, encoding="utf-8", errors="replace")
    (build / "latexmk_output.txt").write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise ReportError("LaTeX compilation failed (see %s)" % (build / "main.log"))
    return build / "main.pdf"


def run_checks(target: Path, pdf: Path, metadata: Dict[str, Any], missing: List[str], mode: str) -> Dict[str, Any]:
    from mo433.report import checks
    from mo433.report.metadata import FIELDS

    log = (target / "build" / "main.log").read_text(encoding="utf-8", errors="replace")
    blg_p = target / "build" / "main.blg"
    blg = blg_p.read_text(encoding="utf-8", errors="replace") if blg_p.exists() else None
    expected = [f for f in EXPECTED_FIGURES] if mode != "draft" else []
    problems = checks.check_log(log, blg, expected)
    values = [str(metadata[k]).strip() for k, _m, _l in FIELDS if k not in missing]
    pdf_res = checks.check_pdf(pdf, values, require_metadata=True)
    problems += pdf_res["problems"]
    from mo433.report.lint import collect

    sources = "\n".join(t for t in collect(target).values() if t)
    n_tables, n_figures = sources.count("\\begin{table}"), sources.count("\\begin{figure}")
    if pdf_res.get("table_captions", 0) < n_tables:
        problems.append("only %d of %d table captions found in the PDF" % (pdf_res.get("table_captions", 0), n_tables))
    if pdf_res.get("figure_captions", 0) < n_figures:
        problems.append("only %d of %d figure captions found in the PDF" % (pdf_res.get("figure_captions", 0), n_figures))
    main_src = (target / "main.tex").read_text(encoding="utf-8")
    if "\\documentclass[11pt,letterpaper]{article}" not in main_src:
        problems.append("main.tex does not declare \\documentclass[11pt,letterpaper]{article}")
    return {"problems": problems, "pdf": pdf_res, "checked": now_iso()}


def build_report(cfg: Dict[str, Any], mode: str, out_dir: Optional[str] = None, compile_pdf: bool = True,
                 source_root: Optional[str] = None) -> Dict[str, Any]:
    from mo433.analysis.summary import write_analysis
    from mo433.pipeline.manifest import verify_study
    from mo433.report.lint import lint

    report_dir = resolve_inside(cfg["paths"]["report_dir"])
    meta_path = cfg["paths"]["metadata_file"]
    summary = None
    figures_made = False
    if mode == "final":
        if cfg["study"].get("synthetic"):
            raise ReportError("the final paper cannot be built from a synthetic configuration")
        root = resolve_inside(cfg["paths"]["output_root"])
        compact = (root / "publication_manifest.json").exists()
        if compact:
            from mo433.publication import verify_export
            verify_export(root)
        verify_study(cfg, root, require_real=True, check_files=not compact)
        summary = write_analysis(cfg, root)
        if summary.get("synthetic"):
            raise ReportError("synthetic summary refused for the final paper")
        target = report_dir
        from mo433.analysis.figures import make_figures

        make_figures(summary, cfg, root, target / "figures")
        figures_made = True
    elif mode == "synthetic":
        if not out_dir:
            raise ReportError("synthetic rendering needs a separate --out directory")
        target = resolve_inside(out_dir)
        if target.resolve() == report_dir.resolve():
            raise ReportError("synthetic rendering must not write into report/")
        root = resolve_inside(source_root) if source_root else target / "outputs"
        verify_study(cfg, root, require_real=False, check_files=True)
        summary = write_analysis(cfg, root)
        try:
            from mo433.analysis.figures import make_figures

            make_figures(summary, cfg, root, target / "figures")
            figures_made = True
        except ImportError as exc:  # matplotlib/numpy missing (e.g. on the work VM)
            LOG.warning("figures skipped in synthetic test: %s", exc)
    elif mode == "draft":
        target = resolve_inside(out_dir or "report_draft")
        if target.resolve() == report_dir.resolve():
            raise ReportError("the draft is built in a separate directory (default report_draft/)")
    else:
        raise ReportError("unknown mode %s" % mode)
    info = assemble(cfg, mode, target, summary, meta_path)
    problems = lint(target, require_figures=figures_made or mode == "final")
    result: Dict[str, Any] = {"mode": mode, "target": str(target), "lint_problems": problems,
                              "missing_metadata": info["missing_metadata"], "compiled": False,
                              "figures_made": figures_made}
    if not figures_made and mode == "synthetic":
        compile_pdf = False  # figures are required to compile; source checks only
        result["compile_skipped"] = "figures unavailable (matplotlib missing)"
    if problems:
        atomic_write_json(target / "report_check.json", result)
        raise ReportError("LaTeX source checks failed: %s" % problems)
    if compile_pdf and (mode == "final" or tex_available()):
        pdf = compile_tex(target)
        chk = run_checks(target, pdf, info["metadata"], info["missing_metadata"], mode)
        result.update(compiled=True, pdf=str(pdf), checks=chk)
        if mode == "final":
            shutil.copy2(str(pdf), str(target / "main.pdf"))
            result["final_pdf"] = str(target / "main.pdf")
        if chk["problems"]:
            atomic_write_json(target / "report_check.json", result)
            raise ReportError("PDF checks failed: %s" % chk["problems"])
    elif compile_pdf:
        result["compile_skipped"] = "TeX not available"
    result["submission_ready"] = bool(mode == "final" and result.get("compiled") and not info["missing_metadata"])
    if info["missing_metadata"]:
        result["metadata_note"] = ("missing cover fields: %s. Fill %s and run: bash scripts/build_report.sh" % (
            describe_missing(info["missing_metadata"]), meta_path))
    atomic_write_json(target / "report_check.json", result)
    return result
