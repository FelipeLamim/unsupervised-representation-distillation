"""Post-compilation checks of the paper (log analysis + PDF inspection with pypdf)."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

LETTER = (612.0, 792.0)
CONCLUSION_TITLE = "Conclusão e sugestões de aprimoramento"
_SPACING_ACCENTS = "˜´`^¨¸˘˙˚˝ˆˇ~"


def normalize(text: str) -> str:
    """Accent-, case- and whitespace-insensitive form for robust PDF text matching."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(ch for ch in t if not unicodedata.combining(ch) and ch not in _SPACING_ACCENTS)
    t = t.replace("\ufb01", "fi").replace("\ufb02", "fl")
    return re.sub(r"\s+", "", t).lower()


def check_log(log_text: str, blg_text: Optional[str], expected_figures: List[str]) -> List[str]:
    problems = []
    if "size11.clo" not in log_text:
        problems.append("11 pt class option not confirmed (size11.clo not loaded)")
    for pat, msg in ((r"Reference `[^']+' on page \d+ undefined", "undefined reference"),
                     (r"Citation `[^']+' on page \d+ undefined", "undefined citation"),
                     (r"There were undefined references", "undefined references"),
                     (r"There were multiply-defined labels", "multiply-defined labels"),
                     (r"! LaTeX Error", "LaTeX error"),
                     (r"File `[^']+' not found", "missing file")):
        for m in re.finditer(pat, log_text):
            problems.append("%s: %s" % (msg, m.group(0)))
    if blg_text is not None:
        for m in re.finditer(r"Warning--I didn't find a database entry for \"([^\"]+)\"", blg_text):
            problems.append("BibTeX entry not found: %s" % m.group(1))
        if re.search(r"\(There (was|were) \d+ error", blg_text):
            problems.append("BibTeX reported errors")
    for fig in expected_figures:
        if fig not in log_text:
            problems.append("figure not included in the PDF: %s" % fig)
    return problems


def check_pdf(pdf: Path, metadata_values: List[str], require_metadata: bool) -> Dict[str, Any]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    problems: List[str] = []
    pages = reader.pages
    sizes = []
    for i, p in enumerate(pages, 1):
        box = p.mediabox
        w, h = float(box.width), float(box.height)
        sizes.append((w, h))
        if abs(w - LETTER[0]) > 0.5 or abs(h - LETTER[1]) > 0.5:
            problems.append("page %d is %.1f x %.1f pt, not US Letter 612 x 792" % (i, w, h))
    texts = [normalize(p.extract_text() or "") for p in pages]
    if not texts:
        problems.append("empty PDF")
        return {"problems": problems, "n_pages": 0}
    first, last = texts[0], texts[-1]
    if normalize("Resumo") not in first:
        problems.append("page 1 does not contain the Resumo")
    for v in metadata_values:
        if require_metadata and normalize(v) not in first:
            problems.append("page 1 does not contain metadata value %r" % v)
    title = normalize(CONCLUSION_TITLE)
    if title not in last:
        problems.append("the last page does not contain '%s'" % CONCLUSION_TITLE)
    earlier = [i + 1 for i, t in enumerate(texts[:-1]) if title in t]
    if earlier:
        problems.append("conclusion heading also appears on page(s) %s: it must start on, and fit in, the last page" % earlier)
    if any("??" in (p.extract_text() or "") for p in pages):
        problems.append("unresolved reference marker '??' found in the PDF text")
    if not any(normalize("Referências") in t for t in texts):
        problems.append("bibliography heading not found")
    joined = "".join(texts)
    fig_caps = set(re.findall(r"figura(\d+):", joined))
    tab_caps = set(re.findall(r"tabela(\d+):", joined))
    return {"problems": problems, "n_pages": len(pages), "page_sizes_pt": sorted(set(sizes)),
            "figure_captions": len(fig_caps), "table_captions": len(tab_caps)}
