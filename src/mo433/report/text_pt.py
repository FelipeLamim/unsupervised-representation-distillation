"""Data-dependent Portuguese text for the paper, generated from summary.json.

Every sentence with a number is produced here from measured records. The
functions handle wins, losses, mixed and inconclusive outcomes explicitly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from mo433.report.latex import big_int, esc, num, pct, pm_signed, signed

SIZE = {"small": "pequeno", "large": "grande"}
PROBE = {"knn": "k-NN", "linear_svm": "SVM linear", "rbf_svm": "SVM RBF"}
SETTING = {"half": "50\\% dos dados não rotulados", "full": "100\\% dos dados não rotulados"}


def fkey(f: float) -> str:
    return repr(float(f))


def flabel(f: float) -> str:
    return "%s\\%%" % num(100 * f, 0)


def join_pt(items: List[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " e " + items[-1]


def fractions(summary: Dict[str, Any]) -> List[float]:
    return sorted({float(e["fraction"]) for e in summary["label_evaluations"]})


def gap(summary, setting, size, probe, f) -> Optional[Dict[str, Any]]:
    return summary["paired"][setting][size][probe][fkey(f)]


def gap_txt(g: Optional[Dict[str, Any]]) -> str:
    if not g:
        return "---"
    return "%s pp" % pm_signed(g["mean_gap"], g["sd_gap"])


def verdict_phrase(v: str) -> str:
    return {"C": "favorável a C pelo critério descritivo", "B": "favorável a B pelo critério descritivo", "inconclusive": "inconclusiva"}[v]


def by_verdict(summary, setting, size, probe) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {"C": [], "B": [], "inconclusive": []}
    for f in fractions(summary):
        g = gap(summary, setting, size, probe, f)
        if g:
            out[g["verdict"]].append(f)
    return out


def verdict_sentence(summary, setting, size, probe) -> str:
    bv = by_verdict(summary, setting, size, probe)
    parts = []
    if bv["C"]:
        parts.append("C supera B pelo critério descritivo com %s dos rótulos" % join_pt([flabel(f) for f in bv["C"]]))
    if bv["B"]:
        parts.append("B supera C pelo critério descritivo com %s" % join_pt([flabel(f) for f in bv["B"]]))
    if bv["inconclusive"]:
        if not bv["C"] and not bv["B"]:
            parts.append("nenhuma diferença supera o critério descritivo (%s)" % join_pt([flabel(f) for f in bv["inconclusive"]]))
        else:
            parts.append("a diferença é inconclusiva com %s" % join_pt([flabel(f) for f in bv["inconclusive"]]))
    return "No aluno %s (%s, %s), %s." % (SIZE[size], PROBE[probe], SETTING[setting], "; ".join(parts))


def change_points(summary, setting, size, probe) -> List[Tuple[float, float, str, str]]:
    fr = fractions(summary)
    out = []
    for a, b in zip(fr, fr[1:]):
        ga, gb = gap(summary, setting, size, probe, a), gap(summary, setting, size, probe, b)
        if ga and gb and ga["verdict"] != gb["verdict"]:
            out.append((a, b, ga["verdict"], gb["verdict"]))
    return out


def classify_overall(summary, setting, probe) -> str:
    """'C', 'B', 'mixed' or 'inconclusive' over sizes and fractions."""
    vs = set()
    for size in ("small", "large"):
        for f in fractions(summary):
            g = gap(summary, setting, size, probe, f)
            if g:
                vs.add(g["verdict"])
    if vs == {"inconclusive"}:
        return "inconclusive"
    if "C" in vs and "B" in vs:
        return "mixed"
    if "C" in vs:
        return "C"
    return "B"


# ---------------------------------------------------------------------- resumo
def resumo(summary: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    dec=summary["decisions"]; em=summary["efficiency"]["models"]
    st=cfg["report"]["main_setting"]; f=float(cfg["report"]["grid_fraction"])
    gs=gap(summary,st,"small","linear_svm",f); gl=gap(summary,st,"large","linear_svm",f)
    overall=classify_overall(summary,st,"linear_svm")
    overall_text={"C":"favorável a C pelo critério descritivo", "B":"favorável a B pelo critério descritivo",
                  "mixed":"misto", "inconclusive":"inconclusiva a comparação"}[overall]
    if overall != "inconclusive" and any(gap(summary,st,size,"linear_svm",frac)["verdict"] == "inconclusive"
                                         for size in ("small","large") for frac in fractions(summary)):
        overall_text += ", com algumas comparações inconclusivas"
    return ("Comparamos no STL-10 o treino direto de uma CNN residual com VICReg (B) à destilação de "
            "características de um DINO ViT-S/16 congelado (C), com pesos iniciais, dados, lotes, otimizador e "
            "atualizações pareados. Os alunos têm %s e %s parâmetros, com três e duas sementes. "
            "A matriz usa %s imagens não rotuladas, %d épocas e lote %d, além da ablação com metade dos dados. "
            "Avaliamos também o aluno aleatório (A) e o professor (D), com k-NN, SVM linear e SVM RBF "
            "em 1, 10, 50 e 100\\%% dos rótulos, três sorteios por fração não integral, k-means e t-SNE. "
            "Na SVM linear com %s dos rótulos, C$-$B foi %s no aluno pequeno e %s no grande (média e DP "
            "entre sementes); o resultado principal é %s. O critério resume a dispersão e os sinais pareados, "
            "sem constituir teste de significância. O treino local da matriz final custou %s GPU-h em B e "
            "%s GPU-h em C, incluindo o forward do professor. Os %s GPU-h do DINO são o custo de uma "
            "configuração publicada de referência; o custo exato do checkpoint utilizado não foi determinado. "
            "O orçamento curto, os objetivos distintos em B/C e a possível sobreposição STL-10/ImageNet "
            "limitam a generalização dos resultados.") % (
                big_int(em["small"]["params"]),big_int(em["large"]["params"]),big_int(dec["main_unlabeled_count"]),
                dec["epochs"],dec["batch_size"],flabel(f),gap_txt(gs),gap_txt(gl),overall_text,
                num(summary["costs"]["totals_gpu_hours"]["B"],3),num(summary["costs"]["totals_gpu_hours"]["C"],3),
                num(summary["costs"]["teacher_pretraining_reference_gpu_hours"],1))


def mean_or_zero(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


# ---------------------------------------------------------------------- results
def results_text(summary: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, str]:
    setting = cfg["report"]["main_setting"]
    out: Dict[str, str] = {}
    fr = fractions(summary)
    acc = summary["accuracy"][setting]
    # Label efficiency.
    lines = []
    for size in ("small", "large"):
        a1, a100 = acc["A"][size]["linear_svm"][fkey(fr[0])], acc["A"][size]["linear_svm"][fkey(fr[-1])]
        b1, b100 = acc["B"][size]["linear_svm"][fkey(fr[0])], acc["B"][size]["linear_svm"][fkey(fr[-1])]
        c1, c100 = acc["C"][size]["linear_svm"][fkey(fr[0])], acc["C"][size]["linear_svm"][fkey(fr[-1])]
        lines.append("No aluno %s, a SVM linear vai de %s\\%% (A), %s\\%% (B) e %s\\%% (C) com %s dos rótulos a "
                     "%s\\%%, %s\\%% e %s\\%% com %s." % (SIZE[size], pct(a1["mean"]), pct(b1["mean"]), pct(c1["mean"]),
                                                         flabel(fr[0]), pct(a100["mean"]), pct(b100["mean"]),
                                                         pct(c100["mean"]), flabel(fr[-1])))
    d1, d100 = acc["D"]["teacher"]["linear_svm"][fkey(fr[0])], acc["D"]["teacher"]["linear_svm"][fkey(fr[-1])]
    lines.append("O professor obtém %s\\%% e %s\\%% nas mesmas frações." % (pct(d1["mean"]), pct(d100["mean"])))
    a_vs_b = []
    for size in ("small", "large"):
        b = acc["B"][size]["linear_svm"][fkey(fr[0])]
        a = acc["A"][size]["linear_svm"][fkey(fr[0])]
        a_vs_b.append("%s pp no aluno %s" % (signed(100 * (b["mean"] - a["mean"])), SIZE[size]))
    lines.append("A diferença B$-$A com %s dos rótulos (%s) indica quanto o pré-treino direto acrescenta ao "
                 "aluno aleatório; é essa a referência para separar ``qualquer pré-treino ajudou'' de "
                 "``a destilação ajudou''." % (flabel(fr[0]), join_pt(a_vs_b)))
    out["label_efficiency"] = " ".join(lines)
    # Paired comparison.
    sents = [verdict_sentence(summary, setting, s, "linear_svm") for s in ("small", "large")]
    for size in ("small", "large"):
        cps = change_points(summary, setting, size, "linear_svm")
        if cps:
            sents.append("No aluno %s a resposta muda entre %s." % (SIZE[size], join_pt(
                ["%s e %s (de %s para %s)" % (flabel(a), flabel(b), verdict_phrase(va), verdict_phrase(vb)) for a, b, va, vb in cps])))
        else:
            sents.append("No aluno %s a classificação da diferença não muda entre as frações de rótulos." % SIZE[size])
    agree = []
    for size in ("small", "large"):
        for p in ("knn", "rbf_svm"):
            same = sum(1 for f in fr if gap(summary, setting, size, p, f) and gap(summary, setting, size, "linear_svm", f)
                       and gap(summary, setting, size, p, f)["verdict"] == gap(summary, setting, size, "linear_svm", f)["verdict"])
            agree.append("%s no aluno %s: %d de %d frações" % (PROBE[p], SIZE[size], same, len(fr)))
    sents.append("Concordância da classificação com a SVM linear: %s." % join_pt(agree))
    out["paired"] = " ".join(sents)
    # Large student seeds.
    big = []
    for row in ("B", "C"):
        r = acc[row]["large"]["linear_svm"][fkey(float(cfg["report"]["grid_fraction"]))]
        big.append("%s: %s" % (row, ", ".join("semente %s = %s\\%%" % (esc(s), pct(v)) for s, v in sorted(r["seed_scores"].items()))))
    out["large_seeds"] = ("Com apenas duas sementes no aluno grande, mostramos as execuções individuais (%s dos rótulos, "
                          "SVM linear): %s. Essa dispersão é uma estimativa fraca e pede cautela adicional." % (
                              flabel(float(cfg["report"]["grid_fraction"])), "; ".join(big)))
    # Clustering.
    cs = summary["clustering_summary"][setting]
    parts = []
    for size in ("small", "large"):
        parts.append("aluno %s: A %s, B %s, C %s" % (SIZE[size], num(cs["A"][size]["nmi_mean"], 3), num(cs["B"][size]["nmi_mean"], 3),
                                                      num(cs["C"][size]["nmi_mean"], 3)))
    out["clustering"] = ("A NMI média do k-means nas características de teste foi: %s; o professor obteve %s." % (
        "; ".join(parts), num(cs["D"]["teacher"]["nmi_mean"], 3)))
    # Efficiency.
    em = summary["efficiency"]["models"]
    lat = lambda n, p: em[n]["latency"].get(p, {}).get("mean_ms")  # noqa: E731
    out["efficiency"] = (
        "O professor tem %s parâmetros, %s vezes o aluno grande (%s) e %s vezes o pequeno (%s), e custa %s GMACs por "
        "imagem a 224 px, contra %s e %s GMACs dos alunos a %d px. Em lote 1 e FP32, a latência média foi %s ms "
        "(professor), %s ms (grande) e %s ms (pequeno). O professor é, portanto, claramente maior que o maior aluno." % (
            big_int(em["teacher"]["params"]), num(em["teacher"]["params"] / float(em["large"]["params"]), 1),
            big_int(em["large"]["params"]), num(em["teacher"]["params"] / float(em["small"]["params"]), 1),
            big_int(em["small"]["params"]), num(em["teacher"]["macs"]["macs"] / 1e9, 2),
            num(em["large"]["macs"]["macs"] / 1e9, 2), num(em["small"]["macs"]["macs"] / 1e9, 2),
            int(em["small"]["input_size"]), num(lat("teacher", "fp32"), 2), num(lat("large", "fp32"), 2), num(lat("small", "fp32"), 2)))
    if lat("teacher", "fp16") > lat("teacher", "fp32"):
        out["efficiency"] += (" O professor foi mais lento em autocast FP16 do que em FP32 nesta sessão "
            "com lote 1. A medição inclui operadores e conversões de autocast; não permite isolar a causa "
            "ou extrapolar para lotes maiores.")
    return out


# ---------------------------------------------------------------------- ablation
def ablation_text(summary: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    ab = summary["ablation_grid"]
    cells = ab["cells"]
    s = []
    for size in ("small", "large"):
        h, f = cells["half"][size], cells["full"][size]
        s.append("No aluno %s, C$-$B passou de %s com metade dos dados para %s com todos." % (
            SIZE[size], gap_txt(h), gap_txt(f)))
    same = ab["same_direction_for_both_sizes"]
    if same is True:
        d = "aumentou" if ab["change_full_minus_half"]["small"] > 0 else "diminuiu"
        s.append("A vantagem de C %s com mais dados nos dois tamanhos (mesma direção)." % d)
    elif same is False:
        s.append("A variação com a quantidade de dados tem sinais opostos nos dois tamanhos, um padrão observado "
                 "com poucas repetições. Isso não estabelece uma interação entre tamanho e quantidade de dados.")
    else:
        s.append("Em pelo menos um tamanho a diferença praticamente não mudou com a quantidade de dados (menos de "
                 "0,1 pp), então não há direção comum a comparar.")
    s.append("Esperávamos, pela hipótese de trabalho, que a vantagem de C encolhesse com mais dados. Como as épocas "
             "foram mantidas fixas, metade dos dados também significa cerca de metade dos passos do otimizador; a "
             "ablação confunde quantidade de dados com número de atualizações.")
    return " ".join(s)


# ---------------------------------------------------------------------- discussion
def _shrink_status(g_from: Dict[str, Any], g_to: Dict[str, Any]) -> str:
    """Does C's advantage shrink from g_from to g_to? Uses descriptive categories, not just the sign of the change."""
    shrinks = g_to["mean_gap"] < g_from["mean_gap"]
    rank = {"C": 2, "inconclusive": 1, "B": 0}
    moved = rank[g_to["verdict"]] - rank[g_from["verdict"]]
    if moved < 0:
        return "apoiada"
    if moved > 0:
        return "contrariada"
    return "direção %s, mas sem mudança de classificação" % ("compatível" if shrinks else "contrária")


def hypothesis_check(summary: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, str]:
    gf = float(cfg["report"]["grid_fraction"])
    res = {}
    low = [f for f in fractions(summary) if f <= gf]
    v = [gap(summary, "half", "small", "linear_svm", f)["verdict"] for f in low]
    if all(x == "C" for x in v):
        res["small_limited"] = "apoiada"
    elif any(x == "B" for x in v):
        res["small_limited"] = "contrariada"
    elif any(x == "C" for x in v):
        res["small_limited"] = "apoiada só em parte das frações"
    else:
        res["small_limited"] = "não determinada (diferenças inconclusivas)"
    main = cfg["report"]["main_setting"]
    res["shrinks_with_size"] = _shrink_status(gap(summary, main, "small", "linear_svm", gf),
                                              gap(summary, main, "large", "linear_svm", gf))
    per_size = [_shrink_status(gap(summary, "half", s, "linear_svm", gf), gap(summary, "full", s, "linear_svm", gf))
                for s in ("small", "large")]
    if per_size[0] == per_size[1]:
        res["shrinks_with_data"] = per_size[0] + " nos dois tamanhos"
    else:
        res["shrinks_with_data"] = "%s no aluno pequeno; %s no grande" % (per_size[0], per_size[1])
    return res


def discussion(summary: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, str]:
    setting = cfg["report"]["main_setting"]
    gf = float(cfg["report"]["grid_fraction"])
    fr = fractions(summary)
    acc = summary["accuracy"][setting]
    em = summary["efficiency"]["models"]
    q: Dict[str, str] = {}
    # Q1
    s1 = [verdict_sentence(summary, setting, s, "linear_svm") for s in ("small", "large")]
    s1.append(verdict_sentence(summary, "half", "small", "linear_svm"))
    s1.append(verdict_sentence(summary, "half", "large", "linear_svm"))
    s1.append("A classificação é descritiva; com duas ou três sementes não constitui evidência de significância estatística.")
    verdicts = {gap(summary, st, size, "linear_svm", f)["verdict"]
                for st in ("half", "full") for size in ("small", "large") for f in fr}
    if len(verdicts) == 1 and next(iter(verdicts)) in ("B", "C"):
        winner = next(iter(verdicts))
        q["q1"] = ("A SVM linear favorece %s pelo critério descritivo nos dois tamanhos, nas quatro frações "
                   "de rótulos e nas duas quantidades de dados. A consistência observada entre as poucas sementes "
                   "não estabelece significância estatística nem garante o mesmo resultado em outros orçamentos." % winner)
    else:
        q["q1"] = " ".join(s1)
    # Q2
    kept = []
    for size in ("small", "large"):
        parts = []
        for f in fr:
            r = summary["retention"][setting][size]["linear_svm"][fkey(f)]
            if r:
                parts.append("%s\\%% em %s" % (num(100 * r["C_over_D"], 0), flabel(f)))
        kept.append("no aluno %s, %s" % (SIZE[size], join_pt(parts)))
    speed16 = em["teacher"]["latency"].get("fp16", {}).get("mean_ms")
    q["q2"] = ("Fração da acurácia de D (SVM linear) retida pelo aluno destilado: %s. Isso vem com %s e %s vezes menos "
               "parâmetros (pequeno e grande) e latência FP32 %s e %s vezes menor%s. A perda pode refletir a menor "
               "capacidade do aluno ou o orçamento curto de destilação; este experimento não identifica suas contribuições." % (
                   "; ".join(kept), num(em["teacher"]["params"] / float(em["small"]["params"]), 1),
                   num(em["teacher"]["params"] / float(em["large"]["params"]), 1),
                   num(em["teacher"]["latency"]["fp32"]["mean_ms"] / em["small"]["latency"]["fp32"]["mean_ms"], 1),
                   num(em["teacher"]["latency"]["fp32"]["mean_ms"] / em["large"]["latency"]["fp32"]["mean_ms"], 1),
                   "" if speed16 is None else " (em FP16, %s e %s vezes)" % (
                       num(speed16 / em["small"]["latency"]["fp16"]["mean_ms"], 1),
                       num(speed16 / em["large"]["latency"]["fp16"]["mean_ms"], 1))))
    # Q3: measured local totals and explicitly hypothetical external accounting.
    c = summary["costs"]
    s3 = []
    for size in ("small", "large"):
        m = c["marginal"].get("%s_%s" % (setting, size))
        if not m:
            continue
        s3.append("No aluno %s, B e C custaram %s e %s min por execução; C$-$B foi %s min, "
                  "com diferença de acurácia de %s pp na SVM linear com %s dos rótulos. "
                  "O forward do professor (%s min) já integra o tempo de C." % (
                      SIZE[size], num(60*m["B_gpu_hours"],1), num(60*m["C_gpu_hours"],1),
                      signed(60*m["delta_gpu_hours"]), signed(m["gap_pp"]), flabel(gf),
                      num(60*m["teacher_forward_gpu_hours"],1)))
        if m["delta_gpu_hours"] < 0 and m["gap_pp"] > 0:
            s3.append("C foi mais rápido e mais acurado nesta medição; não há custo local adicional positivo "
                      "pelo qual dividir o ganho.")
    s3.append("Diferenças pequenas de tempo são sensíveis ao estado da GPU e às sessões de execução; "
              "não usamos razões de ganho por diferença de tempo para ordenar os métodos. "
              "Se P representar um custo externo de referência, o custo nominal de um aluno C é P+$t_C$, "
              "e o incremento frente a B é P+$t_C-t_B$. Para N alunos que compartilhem o professor, "
              "o custo médio nominal é P/N+$t_C$. Essas somas são cenários contábeis: GPU-h de GPUs "
              "diferentes não são unidades equivalentes de computação, e P não é o custo medido do checkpoint.")
    totals=c["totals_gpu_hours"]
    if totals.get("superseded_B_training"):
        s3.append("Os dez treinos B substituídos pela correção numérica consumiram mais %s GPU-h, "
                  "além da matriz final; o treino local registrado, incluindo essa revisão, soma %s GPU-h. "
                  "Isso não inclui uma medição integral do tempo de CPU das sondas ou do desenvolvimento." % (
                      num(totals["superseded_B_training"],3),num(totals["recorded_training_including_superseded"],3)))
    q["q3"] = " ".join(s3)
    # Q4
    ag = summary["agreement"]
    rho10, rho100 = ag[fkey(gf)]["spearman_nmi_vs_linear_svm"], ag[fkey(fr[-1])]["spearman_nmi_vs_linear_svm"]
    s4 = ["A correlação de postos de Spearman entre a NMI do k-means e a acurácia da SVM linear, sobre os codificadores "
          "do cenário principal, foi %s com %s dos rótulos e %s com %s." % (num(rho10, 2), flabel(gf), num(rho100, 2), flabel(fr[-1]))]
    pairs = discordant_pairs(summary, setting, gf)
    if pairs:
        s4.append("Pares com acurácia quase igual (diferença menor que 1 pp) mas NMI diferente em mais de 0,05: %s. "
                  "Nesses casos a sonda tem desempenho semelhante nos dois espaços, mas os exemplos podem não "
                  "formar grupos igualmente compactos; a SVM ajusta fronteiras com rótulos, enquanto k-means agrupa por distância." % join_pt(pairs))
    else:
        s4.append("Não houve pares com acurácia praticamente igual e NMI muito diferente; quando a SVM linear e o "
                  "k-means discordam, a discordância vem acompanhada de diferença de acurácia.")
    q["q4"] = " ".join(s4)
    # Q5
    s5 = []
    for f in fr:
        gs_, gl_ = gap(summary, setting, "small", "linear_svm", f), gap(summary, setting, "large", "linear_svm", f)
        s5.append("%s: %s (pequeno) e %s (grande)" % (flabel(f), gap_txt(gs_), gap_txt(gl_)))
    txt5 = "Em função do número de parâmetros (cenário principal, SVM linear), C$-$B foi: %s." % "; ".join(s5)
    xs = [x for x in summary["crossovers"] if x["probe"] == "linear_svm" and x["axis"] in ("size", "data")]
    n_comp = 2 * len(fr) + 2 * len(fr)  # size comparisons (2 settings) + data comparisons (2 sizes)
    classified = [x for x in xs if all(v != "inconclusive" for v in x["verdicts"].values())]
    if classified:
        desc = []
        for x in classified:
            if x["axis"] == "size":
                desc.append("entre tamanhos com %s dos rótulos (%s)" % (flabel(x["fraction"]), SETTING[x["setting"]]))
            else:
                desc.append("entre quantidades de dados no aluno %s com %s dos rótulos" % (SIZE[x["size"]], flabel(x["fraction"])))
        txt5 += " Há cruzamento descritivo (sinais opostos e as duas diferenças acima da dispersão) %s." % join_pt(desc)
    elif xs:
        txt5 += (" O sinal da média muda em %d das %d comparações entre tamanhos ou entre quantidades de dados, mas "
                 "nenhuma dessas inversões satisfaz o critério dos dois lados; não afirmamos um ponto de cruzamento." % (len(xs), n_comp))
    else:
        txt5 += " Não houve inversão de sinal da média entre tamanhos nem entre quantidades de dados."
    overtakes = [flabel(f) for f in fr if gap(summary, setting, "large", "linear_svm", f)["verdict"] == "B"]
    txt5 += (" B supera C pelo critério descritivo no aluno grande com %s." % join_pt(overtakes) if overtakes else
             " B não supera C pelo critério descritivo no aluno grande em nenhuma fração.")
    increasing = [flabel(f) for f in fr if gap(summary,setting,"large","linear_svm",f)["mean_gap"] > gap(summary,setting,"small","linear_svm",f)["mean_gap"]]
    decreasing = [flabel(f) for f in fr if flabel(f) not in increasing]
    txt5 += " A diferença média aumenta com o tamanho em %s dos rótulos" % (join_pt(increasing) or "nenhuma fração")
    if decreasing: txt5 += "; não aumenta em %s" % join_pt(decreasing)
    q["q5"] = txt5 + ". A ablação de dados é discutida na Seção~\\ref{sec:ablacao}."
    # Q6
    tr = summary["training"]
    trend, still_falling = loss_trend(summary, setting)
    dec = summary["decisions"]
    if trend:
        loss_txt = "Nas três últimas épocas, %s." % join_pt(trend)
        loss_txt = loss_txt[0].upper() + loss_txt[1:]
        loss_txt += (" As perdas ainda caíam no fim do treino, o que sugere otimização ainda em curso, sem provar "
                     "que treinar mais elevaria a acurácia das sondas." if still_falling else
                     " As perdas quase estabilizaram, o que não garante que as representações tenham convergido.")
    else:
        loss_txt = "As curvas de perda não puderam ser avaliadas."
    q["q6"] = ("Cada treino viu %s imagens por %d épocas (%s passos no cenário principal), muito abaixo das centenas de "
               "épocas usadas nos artigos de referência. %s Com 2--3 sementes e três sorteios rotulados, diferenças de "
               "poucos pontos devem ser comparadas à dispersão observada." % (
                   big_int(dec["main_unlabeled_count"]), int(dec["epochs"]),
                   big_int(next(iter(t["total_steps"] for t in tr.values() if t["amount"] == setting), 0)), loss_txt))
    h = hypothesis_check(summary, cfg)
    q["hypothesis"] = ("Hipótese de trabalho versus resultado: (i) C vence com aluno pequeno, poucos dados e poucos "
                       "rótulos: %s; (ii) a vantagem de C diminui com o tamanho do aluno, em 10\\%% dos rótulos: %s; (iii) a vantagem de C "
                       "diminui com mais dados, nessa mesma fração: %s. Esta avaliação descreve apenas o que este experimento, com este "
                       "orçamento, mostra." % (h["small_limited"], h["shrinks_with_size"], h["shrinks_with_data"]))
    return q


def loss_trend(summary: Dict[str, Any], setting: str) -> Tuple[List[str], bool]:
    """Mean relative loss drop over the last three epochs, per method; True if any drop exceeds 2%."""
    trend, still_falling = [], False
    for m in ("B", "C"):
        drops = []
        for t in summary["training"].values():
            if t["method"] == m and t["amount"] == setting and len(t["loss_curve"]) >= 4:
                lc = t["loss_curve"]
                ref = lc[-4]
                drops.append((ref - lc[-1]) / abs(ref) if ref else 0.0)
        if drops:
            d = mean_or_zero(drops)
            still_falling = still_falling or d > 0.02
            trend.append("a perda de %s caiu em média %s\\%%" % (m, num(100 * d, 1)))
    return trend, still_falling


def discordant_pairs(summary, setting, f) -> List[str]:
    """Encoder pairs with near-equal linear-SVM accuracy (< 1 pp) but NMI differing by > 0.05."""
    out = []
    acc = summary["accuracy"][setting]
    items = []
    for size in ("small", "large"):
        for row in ("A", "B", "C"):
            r = acc[row][size]["linear_svm"][fkey(f)]
            c = summary["clustering_summary"][setting].get(row, {}).get(size)
            if r and c:
                items.append(("%s-%s" % (row, SIZE[size]), r["mean"], c["nmi_mean"]))
    r = acc["D"]["teacher"]["linear_svm"][fkey(f)]
    c = summary["clustering_summary"][setting].get("D", {}).get("teacher")
    if r and c:
        items.append(("D", r["mean"], c["nmi_mean"]))
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if abs(items[i][1] - items[j][1]) < 0.01 and abs(items[i][2] - items[j][2]) > 0.05:
                out.append("%s/%s" % (items[i][0], items[j][0]))
    return out


# ---------------------------------------------------------------------- difficulties
def difficulties_from_events(summary: Dict[str, Any]) -> List[str]:
    out = []
    for ev in summary.get("events", []):
        k = ev["kind"]
        if k == "oom_trials":
            out.append("Nos testes de memória, faltou memória de GPU em: %s; o lote comum foi escolhido entre os "
                       "candidatos que couberam em todos os casos." % esc(", ".join(ev["cases"])))
        elif k == "batch_choice":
            ch = ev.get("plan") or {}
            out.append("O benchmark escolheu lote físico %s e projetou %s GPU-h para o estudo completo (%s)." % (
                ev.get("chosen"), num(ch.get("total_hours"), 2), "dentro da meta" if ch.get("fits") else "acima da meta; "
                "mantido o desenho mínimo completo"))
        elif k == "loader":
            out.append("O carregador com aumentos entregou %s imagens/s (B, duas vistas) e %s imagens/s (C, uma vista) "
                       "com %s workers." % (num(ev.get("B_images_per_s"), 0), num(ev.get("C_images_per_s"), 0), ev.get("workers")))
        elif k == "resumed_run":
            out.append("A execução %s foi retomada (tentativas: %s); a retomada partiu da última época completa, sem "
                       "duplicar observações." % (esc(ev["run_id"]), esc(", ".join(str(s) for s in ev["attempts"]))))
        elif k == "amp_skipped_steps":
            continue  # summarized with per-run evidence below
        elif k == "loader_bound_run":
            out.append("Em %s, %s\\%% do tempo de época foi espera pelo carregador." % (esc(ev["run_id"]), num(100 * ev["data_wait_share"], 0)))
        elif k == "diagnostic_flag":
            failed = [kk for kk, vv in (ev.get("checks") or {}).items() if not vv]
            out.append("O codificador %s não passou em: %s." % (esc(ev["encoder_id"]), esc(", ".join(failed))))
        elif k == "linear_svm_convergence":
            out.append("A SVM linear emitiu aviso de convergência em %d ajustes (%s)." % (
                int(ev["n_fits"]), esc(", ".join(ev["encoders"][:6]) + (", ..." if len(ev["encoders"]) > 6 else ""))))
    previous=summary.get("superseded_budget")
    if previous:
        rows=previous["runs"]
        cells=[]
        for st in ("half","full"):
            rr=[r for r in rows if r["run_id"].startswith(st+"_")]
            attempted=sum(r["total_steps"] for r in rr); skipped=sum(r["optimizer_steps_skipped"] for r in rr)
            cells.append("%s: %s/%s atualizações aplicadas (%s\\%% perdidas)" % (
                SETTING[st],big_int(attempted-skipped),big_int(attempted),num(100*skipped/attempted,3)))
        out.append("Na versão inicial, o GradScaler descartou atualizações em B: %s. O scheduler avançava "
                   "por lote tentado mesmo após overflow, de modo que não havia igualdade estrita de atualizações. "
                   "Os dez treinos B foram refeitos desde a inicialização; as avaliações dependentes e a calibração "
                   "foram atualizadas. A correção repete apenas o backward com escala menor sobre o mesmo grafo, "
                   "sem refazer vistas ou atualizar BatchNorm duas vezes. C não perdeu atualizações e foi "
                   "reutilizado sem alteração. Os registros anteriores foram preservados; os contadores por "
                   "execução constam dos artefatos compactos." % "; ".join(cells))
        retries=sum(t.get("overflow_retries") or 0 for t in summary["training"].values())
        out.append("A matriz final tem uma atualização aplicada por lote programado; %s tentativas de backward "
                   "por overflow foram repetidas, sem consumir posições adicionais no scheduler." % big_int(retries))
    return out


# ---------------------------------------------------------------------- conclusion
def conclusion(summary: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    setting = cfg["report"]["main_setting"]
    gf = float(cfg["report"]["grid_fraction"])
    overall = classify_overall(summary, setting, "linear_svm")
    gs, gl = gap(summary, setting, "small", "linear_svm", gf), gap(summary, setting, "large", "linear_svm", gf)
    answer = {
        "C": "Neste orçamento, a destilação a partir do DINO ViT-S/16 superou o treino direto com VICReg nas células "
             "em que a diferença excedeu a dispersão, sem nenhuma vantagem descritiva de B.",
        "B": "Neste orçamento, o treino direto com VICReg superou a destilação nas células com diferença acima da dispersão, sem nenhuma "
             "vantagem descritiva de C.",
        "mixed": "Neste orçamento, a resposta depende da célula: há diferenças acima da dispersão a favor de C e outras a favor de B.",
        "inconclusive": "Neste orçamento, nenhuma diferença entre destilação e treino direto excedeu a dispersão entre "
                        "sementes; o experimento não permite afirmar que uma abordagem seja melhor.",
    }[overall]
    improvements = ["mais sementes independentes, sobretudo no aluno grande, para caracterizar melhor a variabilidade entre treinos",
                    "um orçamento mais longo, com mais épocas e imagens não rotuladas, para verificar se a diferença observada persiste"]
    improvements.append("um B treinado com o próprio método do professor (DINO convolucional), para separar o efeito do "
                        "objetivo do efeito da fonte de supervisão")
    improvements.append("um segundo conjunto fora do ImageNet (por exemplo EuroSAT), para medir o viés de possível "
                        "sobreposição entre STL-10 e o pré-treino do professor")
    improvements.append("variar a ablação em épocas com dados fixos, para separar quantidade de dados de número de "
                        "atualizações")
    items = "\n".join("\\item %s;" % i for i in improvements[:-1]) + "\n\\item %s." % improvements[-1]
    size_direction = "maior" if gl["mean_gap"] > gs["mean_gap"] else "menor"
    data_directions = [summary["ablation_grid"]["change_full_minus_half"][z] for z in ("small", "large")]
    if all(v > 0 for v in data_directions):
        data_pattern = "a vantagem média também cresceu nos dois tamanhos quando aumentamos os dados"
    elif all(v < 0 for v in data_directions):
        data_pattern = "a vantagem média diminuiu nos dois tamanhos quando aumentamos os dados"
    else:
        data_pattern = "a variação com mais dados dependeu do tamanho do aluno"
    return (
        "%s Com %s dos rótulos e SVM linear, C$-$B foi %s no aluno pequeno e %s no grande "
        "(média e DP entre sementes). Esses resultados descrevem dois tamanhos, duas quantidades de dados "
        "e um orçamento de 20 épocas; não são uma conclusão universal sobre destilação.\n\n"
        "A diferença média foi %s no aluno grande nessa fração de rótulos; %s. As poucas repetições "
        "limitam a interpretação desses padrões. A ablação altera simultaneamente dados e atualizações, e a "
        "comparação B/C altera objetivo e fonte de supervisão. Assim, o experimento não isola o efeito da "
        "destilação. Um professor disponível pode ser útil, mas o custo exato de seu pré-treino permanece "
        "desconhecido: a referência externa não é o custo medido do checkpoint.\n\n"
        "\\paragraph{Sugestões de aprimoramento.}\n\\begin{itemize}\n%s\n\\end{itemize}\n" % (
            answer, flabel(gf), gap_txt(gs), gap_txt(gl), size_direction, data_pattern, items))
