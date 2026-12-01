"""Cover-page metadata from one project-local JSON file (no manual LaTeX edits)."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from mo433.ioutil import read_json
from mo433.paths import resolve_inside
from mo433.report.latex import esc, macro

FIELDS = [
    ("course_name", "CourseName", "nome oficial da disciplina"),
    ("student_full_name", "StudentName", "nome completo do(a) aluno(a)"),
    ("student_ra", "StudentRA", "RA"),
    ("submission_date", "SubmissionDate", "data de entrega"),
]


def load_metadata(path: str) -> Tuple[Dict[str, Any], List[str]]:
    data = read_json(resolve_inside(path, must_exist=True))
    missing = []
    for key, _macro, label in FIELDS:
        v = data.get(key)
        if v is None or not str(v).strip():
            missing.append(key)
    return data, missing


def metadata_tex(data: Dict[str, Any], missing: List[str]) -> str:
    out = ["% generated from the metadata file; edit that file, not this one\n"]
    for key, mname, label in FIELDS:
        if key in missing:
            value = "\\textcolor{red}{\\textbf{[FALTANDO: %s]}}" % esc(label)
        else:
            value = esc(str(data[key]).strip())
        out.append(macro(mname, value))
    out.append(macro("MetadataComplete", "true" if not missing else "false"))
    return "".join(out)


def describe_missing(missing: List[str]) -> str:
    labels = {k: lbl for k, _m, lbl in FIELDS}
    return ", ".join("%s (%s)" % (k, labels[k]) for k in missing)
