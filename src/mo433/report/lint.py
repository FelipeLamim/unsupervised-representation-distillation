"""Static checks of the LaTeX tree before compiling (pure Python).

Checks: document class line, balanced environments, every \\input file
exists, every \\ref/\\eqref has a \\label, labels are unique, every \\cite key
exists in the .bib, and (optionally) every \\includegraphics file exists.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Set

CLASS_LINE = r"\documentclass[11pt,letterpaper]{article}"
EXTERNAL_INPUTS = {"glyphtounicode", "glyphtounicode.tex"}  # provided by TeX Live, not by the project
RE_COMMENT = re.compile(r"(?<!\\)%.*")
RE_INPUT = re.compile(r"\\(?:input|include)\{([^}]+)\}")
RE_LABEL = re.compile(r"\\label\{([^}]+)\}")
RE_REF = re.compile(r"\\(?:ref|eqref|pageref|autoref)\{([^}]+)\}")
RE_CITE = re.compile(r"\\cite[tp]?\*?(?:\[[^\]]*\])?\{([^}]+)\}")
RE_GRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
RE_BEGIN = re.compile(r"\\(begin|end)\{([^}]+)\}")
RE_BIBKEY = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")


def strip_comments(text: str) -> str:
    return "\n".join(RE_COMMENT.sub("", line) for line in text.splitlines())


def _resolve(root: Path, name: str) -> Path:
    p = root / name
    return p if p.suffix == ".tex" else p.with_name(p.name + ".tex")


def collect(root: Path, main: str = "main.tex") -> Dict[str, str]:
    """Main file plus every file reachable through \\input/\\include."""
    seen: Dict[str, str] = {}
    stack = [main]
    while stack:
        name = stack.pop()
        path = root / name if name.endswith(".tex") else _resolve(root, name)
        key = path.relative_to(root).as_posix()
        if key in seen:
            continue
        if not path.exists():
            seen[key] = None  # type: ignore[assignment]
            continue
        text = strip_comments(path.read_text(encoding="utf-8"))
        seen[key] = text
        for inc in RE_INPUT.findall(text):
            if inc in EXTERNAL_INPUTS:
                continue
            stack.append(inc if inc.endswith(".tex") else inc + ".tex")
    return seen


def bib_keys(bib: Path) -> Set[str]:
    return set(RE_BIBKEY.findall(bib.read_text(encoding="utf-8")))


def lint(root: Path, require_figures: bool = True, main: str = "main.tex", bib: str = "references.bib") -> List[str]:
    problems: List[str] = []
    files = collect(root, main)
    for name, text in files.items():
        if text is None:
            problems.append("missing input file: %s" % name)
    texts = {k: v for k, v in files.items() if v is not None}
    main_text = texts.get(main, "")
    if CLASS_LINE not in main_text:
        problems.append("main.tex must use %s" % CLASS_LINE)
    labels: Dict[str, str] = {}
    for name, text in texts.items():
        for lab in RE_LABEL.findall(text):
            if lab in labels:
                problems.append("duplicate label %s (%s, %s)" % (lab, labels[lab], name))
            labels[lab] = name
        stack: List[str] = []
        for kind, env in RE_BEGIN.findall(text):
            if kind == "begin":
                stack.append(env)
            else:
                if not stack or stack[-1] != env:
                    problems.append("unbalanced \\end{%s} in %s" % (env, name))
                else:
                    stack.pop()
        if stack:
            problems.append("unclosed environments %s in %s" % (stack, name))
        if not _braces_ok(text):
            problems.append("unbalanced braces in %s" % name)
    all_text = "\n".join(texts.values())
    for ref in RE_REF.findall(all_text):
        for r in ref.split(","):
            if r.strip() not in labels:
                problems.append("undefined reference: %s" % r.strip())
    keys = bib_keys(root / bib) if (root / bib).exists() else set()
    if not keys:
        problems.append("bibliography %s missing or empty" % bib)
    cited = set()
    for group in RE_CITE.findall(all_text):
        for k in group.split(","):
            cited.add(k.strip())
    for k in sorted(cited - keys):
        problems.append("citation without BibTeX entry: %s" % k)
    if require_figures:
        for g in RE_GRAPHICS.findall(all_text):
            candidates = [root / g, root / "figures" / g, root / (g + ".pdf"), root / "figures" / (g + ".pdf")]
            if not any(c.exists() for c in candidates):
                problems.append("figure file missing: %s" % g)
    return problems


def _braces_ok(text: str) -> bool:
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


def cited_keys(root: Path, main: str = "main.tex") -> Set[str]:
    texts = [t for t in collect(root, main).values() if t]
    out = set()
    for t in texts:
        for group in RE_CITE.findall(t):
            out.update(k.strip() for k in group.split(","))
    return out
