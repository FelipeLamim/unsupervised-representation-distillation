"""LaTeX tables generated from summary.json (no hand-typed numbers)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from mo433.report.latex import big_int, esc, num, pct, pm, pm_signed

ROW_NAMES = {"A": "A (aleatório)", "B": "B (VICReg)", "C": "C (destilado)", "D": "D (professor)"}
SIZE_NAMES = {"small": "pequeno", "large": "grande", "teacher": "ViT-S/16"}
PROBE_NAMES = {"knn": "k-NN (cosseno)", "linear_svm": "SVM linear", "rbf_svm": "SVM RBF"}
SETTING_NAMES = {"half": "50\\%", "full": "100\\%"}
VERDICT_MARK = {"C": "$^{\\mathrm{C}}$", "B": "$^{\\mathrm{B}}$", "inconclusive": "$^{\\circ}$"}


def fkey(f: float) -> str:
    return repr(float(f))


def frac_label(f: float) -> str:
    return "%s\\%%" % num(100 * f, 0)


def _table(label: str, caption: str, colspec: str, header: List[str], body: List[List[str]], notes: str = "",
           size: str = "\\small", rules_after: Optional[List[int]] = None) -> str:
    rules_after = set(rules_after or [])
    lines = ["\\begin{table}[htbp]", "\\centering", size, "\\caption{%s}" % caption, "\\label{%s}" % label,
             "\\begin{adjustbox}{max width=\\linewidth}",
             "\\begin{tabular}{%s}" % colspec, "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, row in enumerate(body):
        lines.append(" & ".join(row) + " \\\\")
        if i in rules_after:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    if notes:
        lines.append("\\par\\smallskip\\parbox{0.95\\linewidth}{\\footnotesize %s}" % notes)
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def _fractions(summary: Dict[str, Any]) -> List[float]:
    return sorted({float(e["fraction"]) for e in summary["label_evaluations"]})


def _setting_n(summary: Dict[str, Any], setting: str) -> str:
    return big_int(summary["amount_counts"][setting])


def accuracy_table(summary: Dict[str, Any], setting: str, probe: str, label: str) -> str:
    fr = _fractions(summary)
    acc = summary["accuracy"][setting]
    body = []
    for size in ("small", "large"):
        for row in ("A", "B", "C"):
            cells = [ROW_NAMES[row], SIZE_NAMES[size]]
            for f in fr:
                r = acc[row][size][probe][fkey(f)]
                cells.append(pm(r["mean"], r["sd_seed"]) if r else "---")
            body.append(cells)
    cells = [ROW_NAMES["D"], SIZE_NAMES["teacher"]]
    for f in fr:
        r = acc["D"]["teacher"][probe][fkey(f)]
        cells.append(pm(r["mean"], None) if r else "---")
    body.append(cells)
    caption = ("Acurácia de teste (\\%%) com %s, dados não rotulados: %s (%s imagens). Média $\\pm$ DP amostral entre "
               "sementes de treino (3 sementes no aluno pequeno, 2 no grande); cada semente é antes a média dos sorteios "
               "rotulados. D é um único checkpoint, sem variância de semente." % (
                   PROBE_NAMES[probe], SETTING_NAMES[setting], _setting_n(summary, setting)))
    notes = "A e D não usam o conjunto não rotulado e são compartilhados entre as duas quantidades de dados."
    return _table(label, caption, "ll" + "c" * len(fr), ["Linha", "Aluno"] + [frac_label(f) for f in fr], body, notes,
                  rules_after=[2, 5])


def draw_sd_table(summary: Dict[str, Any], setting: str, probe: str, label: str) -> str:
    fr = [f for f in _fractions(summary) if f < 1.0]
    acc = summary["accuracy"][setting]
    body = []
    for size in ("small", "large"):
        for row in ("A", "B", "C"):
            cells = [ROW_NAMES[row], SIZE_NAMES[size]]
            for f in fr:
                r = acc[row][size][probe][fkey(f)]
                cells.append(pct(r["within_seed_draw_sd"], 2) if r else "---")
            body.append(cells)
    cells = [ROW_NAMES["D"], SIZE_NAMES["teacher"]]
    for f in fr:
        r = acc["D"]["teacher"][probe][fkey(f)]
        cells.append(pct(r["within_seed_draw_sd"], 2) if r else "---")
    body.append(cells)
    caption = ("Variabilidade entre sorteios rotulados dentro de uma semente (DP agrupado, pontos percentuais), %s, "
               "dados %s. Em 100\\%% de rótulos há um único conjunto, logo não há variação de sorteio." % (
                   PROBE_NAMES[probe], SETTING_NAMES[setting]))
    return _table(label, caption, "ll" + "c" * len(fr), ["Linha", "Aluno"] + [frac_label(f) for f in fr], body,
                  rules_after=[2, 5])


def large_seed_table(summary: Dict[str, Any], probe: str, label: str) -> str:
    fr = _fractions(summary)
    body = []
    for setting in ("shared", "half", "full"):
        acc = summary["accuracy"]["full" if setting == "shared" else setting]
        for row in (("A",) if setting == "shared" else ("B", "C")):
            r0 = acc[row]["large"][probe][fkey(fr[0])]
            seeds = sorted(r0["seed_scores"]) if r0 else []
            for s in seeds:
                cells = ["---" if setting == "shared" else SETTING_NAMES[setting], ROW_NAMES[row], esc(s)]
                for f in fr:
                    r = acc[row]["large"][probe][fkey(f)]
                    cells.append(pct(r["seed_scores"][s]) if r else "---")
                body.append(cells)
    caption = ("Aluno grande: acurácia (\\%%) de cada semente de treino (%s). Com duas sementes o DP é uma estimativa "
               "fraca; A é mostrado uma única vez, pois não depende dos dados não rotulados." % PROBE_NAMES[probe])
    return _table(label, caption, "lll" + "c" * len(fr), ["Dados", "Linha", "Semente"] + [frac_label(f) for f in fr], body,
                  rules_after=[3])


def paired_table(summary: Dict[str, Any], setting: str, label: str) -> str:
    fr = _fractions(summary)
    body = []
    for size in ("small", "large"):
        for probe in ("knn", "linear_svm", "rbf_svm"):
            cells = [SIZE_NAMES[size], PROBE_NAMES[probe]]
            for f in fr:
                g = summary["paired"][setting][size][probe][fkey(f)]
                cells.append(pm_signed(g["mean_gap"], g["sd_gap"]) + VERDICT_MARK[g["verdict"]] if g else "---")
            body.append(cells)
    caption = ("Diferença pareada C$-$B (pontos percentuais) por semente e sorteio, média $\\pm$ DP entre sementes, "
               "dados %s. $^{\\mathrm{C}}$/$^{\\mathrm{B}}$: favorece C/B pelo critério descritivo da "
               "Seção~\\ref{sec:estatistica}; $^{\\circ}$: inconclusiva. As marcas não indicam significância estatística."
               % SETTING_NAMES[setting])
    return _table(label, caption, "ll" + "c" * len(fr), ["Aluno", "Sonda"] + [frac_label(f) for f in fr], body,
                  rules_after=[2])


def ablation_table(summary: Dict[str, Any], label: str) -> str:
    ab = summary["ablation_grid"]
    body = []
    for setting in ("half", "full"):
        cells = ["%s (%s imagens)" % (SETTING_NAMES[setting], _setting_n(summary, setting))]
        for size in ("small", "large"):
            g = ab["cells"][setting][size]
            cells.append(pm_signed(g["mean_gap"], g["sd_gap"]) + VERDICT_MARK[g["verdict"]] if g else "---")
        body.append(cells)
    ch = ab["change_full_minus_half"]
    body.append(["Variação (100\\% $-$ 50\\%)"] + [pm_signed(ch.get(s), None) if s in ch else "---" for s in ("small", "large")])
    same = ab["same_direction_for_both_sizes"]
    note = {True: "A variação tem o mesmo sinal nos dois tamanhos.", False: "A variação tem sinais opostos nos dois tamanhos.",
            None: "A direção da variação não está definida (variação abaixo de 0,1 pp em pelo menos um tamanho)."}[same]
    caption = ("Ablação obrigatória (quantidade de dados não rotulados $\\times$ tamanho do aluno): diferença pareada "
               "C$-$B em pontos percentuais, %s com %s dos rótulos. Média $\\pm$ DP entre sementes. %s" % (
                   PROBE_NAMES[ab["probe"]], frac_label(ab["fraction"]), note))
    return _table(label, caption, "lcc", ["Dados não rotulados", "Aluno pequeno", "Aluno grande"], body, rules_after=[1])


def efficiency_table(summary: Dict[str, Any], label: str) -> str:
    eff=summary["efficiency"]["models"]; body=[]; heads=[]
    for name in ("small","large","teacher"):
        m=eff[name]; lat=m["latency"]
        body.append(["Aluno "+SIZE_NAMES[name] if name!="teacher" else "Professor",str(m["feature_dim"]),
                     big_int(m["params"]),num(m["macs"]["macs"]/1e9,3),num(m["macs"]["flops"]/1e9,3),
                     num(lat.get("fp32",{}).get("mean_ms"),2),num(lat.get("fp16",{}).get("mean_ms"),2)])
        h=m.get("train_only_heads_params") or {}
        if h: heads.append("%s: %s/%s" % (SIZE_NAMES[name],big_int(h["B_vicreg_projector"]),big_int(h["C_distill_projector"])))
    dev=esc(str(summary["efficiency"].get("device",{}).get("name","?")))
    sample=eff["small"]["latency"]["fp32"]
    caption=("Eficiência do backbone: alunos a 96 px e professor a 224 px. FLOPs = 2 $\\times$ MACs "
             "(convoluções, camadas lineares e atenção; exclui normalização, ativação, softmax e pooling). "
             "Latência média em ms, lote 1, %s: %d forwards de aquecimento e %d medições por precisão, "
             "eventos e sincronização CUDA por medição; entrada normalizada já na GPU, sem carregador, "
             "transferência ou projetor. FP16 usa autocast, sem converter permanentemente os pesos.") % (dev,sample["warmup"],sample["iters"])
    return _table(label,caption,"lrrrrrr",["Modelo","Dim.","Parâmetros","GMACs","GFLOPs","FP32 (ms)","FP16 (ms)"],body,
                  "Parâmetros dos projetores de treino B/C (descartados na avaliação): "+"; ".join(heads)+".")


def clustering_table(summary: Dict[str, Any], setting: str, label: str) -> str:
    cs = summary["clustering_summary"][setting]
    body = []
    for size in ("small", "large"):
        for row in ("A", "B", "C"):
            c = cs.get(row, {}).get(size)
            body.append([ROW_NAMES[row], SIZE_NAMES[size], pm(c["nmi_mean"], c["nmi_sd"], 3, 1.0) if c else "---",
                         pm(c["ari_mean"], c["ari_sd"], 3, 1.0) if c else "---"])
    c = cs.get("D", {}).get("teacher")
    body.append([ROW_NAMES["D"], SIZE_NAMES["teacher"], pm(c["nmi_mean"], None, 3, 1.0) if c else "---",
                 pm(c["ari_mean"], None, 3, 1.0) if c else "---"])
    caption = ("k-means (10 grupos, semente e n\\_init fixos) nas características de teste, avaliado com NMI e ARI "
               "contra os rótulos verdadeiros (usados só na pontuação); dados %s. Média $\\pm$ DP entre sementes." %
               SETTING_NAMES[setting])
    return _table(label, caption, "llcc", ["Linha", "Aluno", "NMI", "ARI"], body, rules_after=[2, 5])


def diagnostics_table(summary: Dict[str, Any], label: str) -> str:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for eid, d in summary["diagnostics"].items():
        key = "%s|%s|%s" % (d["setting"], d["row"], d["size"])
        groups.setdefault(key, []).append(d)
    order = []
    for row, sizes in (("D", ["teacher"]), ("A", ["small", "large"])):
        for s in sizes:
            order.append(("shared", row, s))
    for st in ("half", "full"):
        for row in ("B", "C"):
            for s in ("small", "large"):
                order.append((st, row, s))
    body = []
    from mo433.analysis.stats import mean

    for st, row, s in order:
        g = groups.get("%s|%s|%s" % (st, row, s))
        if not g:
            continue
        setting_txt = "---" if st == "shared" else SETTING_NAMES[st]
        body.append([ROW_NAMES[row], SIZE_NAMES[s], setting_txt, pct(mean([x["knn_accuracy"] for x in g])),
                     num(mean([x["std_ratio"] for x in g]), 3), num(mean([x["nmi_train"] for x in g]), 3),
                     "%d/%d" % (sum(1 for x in g if x["passed"]), len(g))])
    caption = ("Diagnósticos de colapso numa divisão estratificada fixa do conjunto rotulado de treino: k-NN (\\%, "
               "acaso = 10\\%), razão de DP por coordenada das características normalizadas (média dos DPs "
               "$\\times\\sqrt{d}$; perto de 0 indica colapso) e NMI do k-means. Médias sobre sementes; última coluna: "
               "execuções que passam nos três critérios.")
    return _table(label, caption, "lllcccc", ["Linha", "Aluno", "Dados", "k-NN diag.", "Razão DP", "NMI", "Aprov."],
                  body, size="\\small")


def calibration_table(summary: Dict[str, Any], label: str) -> str:
    cal = summary["calibration"]
    body = []
    for r in cal["grid"]["linear_svm"]:
        body.append(["SVM linear", num(r["hyper"]["C"], 3), "---", pct(r["mean"], 2), pct(r["std"], 2)])
    for r in cal["grid"]["rbf_svm"]:
        body.append(["SVM RBF", num(r["hyper"]["C"], 3), num(r["hyper"]["gamma"], 3), pct(r["mean"], 2), pct(r["std"], 2)])
    ch = cal["chosen"]
    caption = ("Escolha única dos hiperparâmetros das SVMs por validação cruzada estratificada (%d dobras) dentro do "
               "conjunto rotulado de treino completo, usando o checkpoint %s. Escolhidos: SVM linear C = %s; SVM RBF "
               "C = %s, $\\gamma$ = %s. Esses valores foram aplicados a todos os codificadores." % (
                   int(cal["folds"]), esc(cal["encoder_id"]), num(ch["linear_svm"]["C"], 3), num(ch["rbf_svm"]["C"], 3),
                   num(ch["rbf_svm"]["gamma"], 3)))
    return _table(label, caption, "lcccc", ["Sonda", "C", "$\\gamma$", "Acurácia CV (\\%)", "DP dobras"], body,
                  size="\\small", rules_after=[len(cal["grid"]["linear_svm"]) - 1])


def budget_table(summary: Dict[str, Any], label: str) -> str:
    body=[]
    for setting in ("half","full"):
        for method in ("B","C"):
            rs=[t for t in summary["training"].values() if t["amount"]==setting and t["method"]==method]
            if not rs: continue
            t=rs[0]
            body.append([SETTING_NAMES[setting],method,big_int(t["n_images"]),str(t["epochs"]),str(t["steps_per_epoch"]),
                         big_int(t["total_steps"]),"%s/%s" % (big_int(sum(r["optimizer_steps_applied"] for r in rs)),
                                                              big_int(sum(r["total_steps"] for r in rs)))])
    caption=("Orçamento da matriz final. Lote físico e efetivo %d, sem acumulação; lotes incompletos descartados. "
             "Passos/exec. conta lotes programados por execução; aplic./prog. soma atualizações e lotes nas cinco "
             "sementes/tamanhos de cada linha. B usa duas vistas e C uma vista por imagem. Tentativas de backward "
             "repetidas por overflow não consomem lotes nem posições do scheduler.") % summary["decisions"]["batch_size"]
    return _table(label,caption,"llrrrrr",["Dados","Linha","Imagens","Épocas","Passos/ép.","Passos/exec.","Aplic./prog."],body,rules_after=[1])


def overflow_table(summary: Dict[str, Any], label: str) -> str:
    old=summary.get("superseded_budget")
    if not old: return ""
    rec={r["run_id"]:r for r in old["runs"]}; body=[]
    pairs=sorted({(t["size"],t["seed"]) for t in summary["training"].values()},key=lambda p:(p[0]=="large",p[1]))
    for size,seed in pairs:
        counts=[]
        for st in ("half","full"):
            rid="%s_%s_B_s%d" % (st,size,seed)
            counts.append(str(rec[rid]["optimizer_steps_skipped"]))
        retries=[str(summary["training"]["%s_%s_B_s%d" % (st,size,seed)].get("overflow_retries") or 0) for st in ("half","full")]
        body.append([SIZE_NAMES[size],str(seed)]+counts+retries)
    return _table(label,"Correção de B por execução. Atualizações perdidas na versão original (50\\%/100\\% dos dados) "
                  "e backward repetidos na versão final. C não perdeu atualizações; todos os treinos finais B/C "
                  "aplicaram integralmente o orçamento da Tabela~\\ref{tab:orcamento}.","llrrrr",
                  ["Aluno","Semente","Perdidas 50\\%","Perdidas 100\\%","Repet. 50\\%","Repet. 100\\%"],body)


def benchmark_table(summary: Dict[str, Any], label: str) -> str:
    b = summary["benchmark"]
    res = str(summary["decisions"]["student_input_size"])
    tim = b["timings_by_resolution"].get(res) or list(b["timings_by_resolution"].values())[0]
    body = []
    lb = b["loader"]
    best_b = max(lb["B_two_views"], key=lambda r: r["images_per_s"])
    body.append(["Carregador B (2 vistas)", "---", num(best_b["images_per_s"], 0), "%d workers" % best_b["workers"]])
    body.append(["Carregador C (1 vista)", "---", num(lb["C_one_view"]["images_per_s"], 0), "%d workers" % lb["C_one_view"]["workers"]])
    body.append(["Professor, forward 224 px", "---", num(b["teacher_forward"]["images_per_s"], 0), esc(b["teacher_forward"]["precision"])])
    for size in ("small", "large"):
        for m in ("B", "C"):
            k = "%s_%s" % (m, size)
            peak = b["memory_trials"][str(b["chosen_batch"])][k].get("peak_bytes", 0) / 2 ** 30
            body.append(["%s: lote sintético" % m, SIZE_NAMES[size], num(tim["compute"][k]["images_per_s"], 0),
                         "pico %s GiB" % num(peak, 2)])
            body.append(["%s: ponta a ponta" % m, SIZE_NAMES[size], num(tim["end_to_end"][k]["images_per_s"], 0), ""])
    dev = esc(str(b["device"].get("name", "?")))
    caption = ("Benchmark antes da matriz de produção (%s, lote %d, autocast FP16 no treino, perdas em FP32). "
               "Vazão média: 10 passos de aquecimento e 40 cronometrados; carregador, 10 e 60 lotes. "
               "O lote sintético inclui adaptador, cópia CPU--GPU, forward, backward e atualização, sem carregador. "
               "Ponta a ponta usa dados e aumentos reais. Tempos de parede com sincronização CUDA nas fronteiras; "
               "sessões curtas independentes, sem repetições externas ou controle de clocks." % (dev, int(b["chosen_batch"])))
    return _table(label, caption, "llrl", ["Medição", "Aluno", "Imagens/s", "Observação"], body, size="\\small")


def cost_table(summary: Dict[str, Any], label: str) -> str:
    c = summary["costs"]
    body = []
    for setting in ("half", "full"):
        for size in ("small", "large"):
            for m in ("B", "C"):
                cell = c["by_cell"].get("%s_%s_%s" % (setting, size, m))
                if not cell:
                    continue
                share = "---"
                if m == "C" and cell["gpu_hours_mean"] > 0:
                    share = "%s\\%%" % num(100 * cell["teacher_forward_gpu_hours_mean"] / cell["gpu_hours_mean"], 0)
                body.append([SETTING_NAMES[setting], SIZE_NAMES[size], m, num(cell["gpu_hours_mean"] * 60, 1),
                             share, str(cell["n_runs"])])
    t = c["totals_gpu_hours"]
    caption = ("Custo medido por execução (minutos de GPU, média entre sementes) e fração do tempo de C gasta no "
               "forward do professor (já contida no tempo de C, não somada de novo). Totais do estudo: B %s GPU-h, "
               "C %s GPU-h (dos quais %s GPU-h de forward do professor), extração de características %s GPU-h, "
               "benchmark %s GPU-h. Pré-treino do professor (externo, único): %s GPU-h na configuração de "
               "referência; %s GPU-h na extrapolação descrita no texto." % (
                   num(t["B"], 3), num(t["C"], 3), num(t["teacher_forward_within_C"], 3), num(t["feature_extraction"], 3),
                   num(t["benchmark_one_time"], 3), num(c["teacher_pretraining_reference_gpu_hours"], 1),
                   num(c["teacher_pretraining_extrapolated_gpu_hours"], 1)))
    return _table(label, caption, "lllrrr", ["Dados", "Aluno", "Linha", "Min. GPU/exec.", "Forward prof.", "Execuções"],
                  body, size="\\small")


def all_tables(summary: Dict[str, Any]) -> Dict[str, str]:
    out = {
        "overflow": overflow_table(summary, "tab:overflow"),
        "efficiency": efficiency_table(summary, "tab:eficiencia"),
        "budget": budget_table(summary, "tab:orcamento"),
        "benchmark": benchmark_table(summary, "tab:benchmark"),
        "calibration": calibration_table(summary, "tab:calibracao"),
        "diagnostics": diagnostics_table(summary, "tab:diagnosticos"),
        "ablation": ablation_table(summary, "tab:ablacao"),
        "costs": cost_table(summary, "tab:custos"),
        "large_seeds": large_seed_table(summary, "linear_svm", "tab:sementes-grande"),
    }
    for setting in ("half", "full"):
        out["paired_%s" % setting] = paired_table(summary, setting, "tab:pareado-%s" % setting)
        out["clustering_%s" % setting] = clustering_table(summary, setting, "tab:kmeans-%s" % setting)
        for probe in ("knn", "linear_svm", "rbf_svm"):
            out["acc_%s_%s" % (setting, probe)] = accuracy_table(summary, setting, probe,
                                                                 "tab:acc-%s-%s" % (setting, probe.replace("_", "-")))
        out["drawsd_%s" % setting] = draw_sd_table(summary, setting, "linear_svm", "tab:sorteios-%s" % setting)
    for probe in ("knn", "rbf_svm"):
        out["large_seeds_%s" % probe] = large_seed_table(summary, probe, "tab:sementes-grande-%s" % probe.replace("_", "-"))
    return out
