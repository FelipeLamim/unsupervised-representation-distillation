"""LaTeX helpers: escaping and Brazilian-Portuguese number formatting."""
from __future__ import annotations

from typing import Optional

_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(text: str) -> str:
    return "".join(_ESC.get(ch, ch) for ch in str(text))


def num(x: Optional[float], nd: int = 1) -> str:
    """pt-BR number: decimal comma and '.' thousands, e.g. 1161.6 -> '1.161{,}6'. None -> '---'."""
    if x is None:
        return "---"
    s = ("%." + str(int(nd)) + "f") % float(x)
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    sign = "-" if s.startswith("-") else ""
    s = s.lstrip("-")
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        groups = []
        while whole:
            groups.insert(0, whole[-3:])
            whole = whole[:-3]
        whole = ".".join(groups)
    return sign + whole + ("{,}" + frac if frac else "")


def signed(x: Optional[float], nd: int = 1) -> str:
    if x is None:
        return "---"
    s = num(x, nd)
    return ("+" + s) if not s.startswith("-") and float(x) >= 0 else s.replace("-", "$-$", 1)


def pct(x: Optional[float], nd: int = 1) -> str:
    return num(None if x is None else 100.0 * float(x), nd)


def pm(mean_v: Optional[float], sd_v: Optional[float], nd: int = 1, scale: float = 100.0) -> str:
    if mean_v is None:
        return "---"
    m = num(scale * mean_v, nd)
    if sd_v is None:
        return m
    return "%s $\\pm$ %s" % (m, num(scale * sd_v, nd))


def pm_signed(mean_v: Optional[float], sd_v: Optional[float], nd: int = 1, scale: float = 100.0) -> str:
    if mean_v is None:
        return "---"
    m = signed(scale * mean_v, nd)
    if sd_v is None:
        return m
    return "%s $\\pm$ %s" % (m, num(scale * sd_v, nd))


def big_int(n: Optional[float]) -> str:
    """12345678 -> '12.345.678' (thousands separator in pt-BR)."""
    if n is None:
        return "---"
    s = "{:,}".format(int(round(float(n))))
    return s.replace(",", ".")


def macro(name: str, value: str) -> str:
    if not name.isalpha():
        raise ValueError("LaTeX macro names must be letters only: %r" % name)
    return "\\newcommand{\\%s}{%s}\n" % (name, value)
