#!/usr/bin/env python3
"""Dependency-free static checks for the project sources (works on Python >= 3.7).

1. every file compiles;
2. no undefined names (scope-aware: module, class, function, lambda, comprehension);
3. ``from mo433.x import y`` and ``module.attr`` resolve to names defined in project modules;
4. calls to project functions/classes match their signatures (positional count, keyword names,
   required parameters), when the callee can be resolved statically.

These checks catch typos and interface drift in code that cannot be executed where the
ML libraries are missing. They complement, and do not replace, the unit and smoke tests.
"""
from __future__ import annotations

import ast
import builtins
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__builtins__", "__package__",
                                 "__loader__", "__path__", "__annotations__", "__dict__", "__module__", "__qualname__"}
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp,
          ast.GeneratorExp)


def files() -> List[Path]:
    out = sorted(SRC.rglob("*.py")) + sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "tools").glob("*.py"))
    return [p for p in out if ".test_tmp" not in p.parts]


def module_name(path: Path) -> str:
    base = SRC if SRC in path.parents else ROOT
    parts = list(path.relative_to(base).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def target_names(t: ast.AST) -> List[str]:
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, (ast.Tuple, ast.List)):
        return [n for e in t.elts for n in target_names(e)]
    if isinstance(t, ast.Starred):
        return target_names(t.value)
    return []


def iter_scope(node: ast.AST):
    """Yield nodes belonging to ``node``'s scope; nested scope nodes are yielded but not entered."""
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        roots: List[ast.AST] = [node.elt] + list(node.generators)
    elif isinstance(node, ast.DictComp):
        roots = [node.key, node.value] + list(node.generators)
    elif isinstance(node, ast.Lambda):
        roots = [node.body]
    else:
        roots = list(getattr(node, "body", []))
    stack = list(reversed(roots))
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, SCOPES):
            continue
        for child in reversed(list(ast.iter_child_nodes(n))):
            if isinstance(child, (ast.arguments,)):
                continue
            stack.append(child)


def bindings(node: ast.AST) -> Set[str]:
    bound: Set[str] = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        a = node.args
        for arg in list(getattr(a, "posonlyargs", [])) + list(a.args) + list(a.kwonlyargs):
            bound.add(arg.arg)
        for arg in (a.vararg, a.kwarg):
            if arg is not None:
                bound.add(arg.arg)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        for g in node.generators:
            bound.update(target_names(g.target))
    for n in iter_scope(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                bound.update(target_names(t))
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
            bound.update(target_names(n.target))
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            bound.update(target_names(n.target))
        elif isinstance(n, (ast.With, ast.AsyncWith)):
            for item in n.items:
                if item.optional_vars is not None:
                    bound.update(target_names(item.optional_vars))
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, ast.Import):
            for a in n.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                bound.add(a.asname or a.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            bound.update(n.names)
        elif type(n).__name__ == "NamedExpr":
            bound.update(target_names(n.target))  # type: ignore[attr-defined]
    return bound


class Module:
    def __init__(self, path: Path):
        self.path = path
        self.name = module_name(path)
        self.source = path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source, filename=str(path))
        self.top = bindings(self.tree)
        self.functions: Dict[str, ast.AST] = {}
        self.classes: Dict[str, ast.ClassDef] = {}
        for n in self.tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions[n.name] = n
            elif isinstance(n, ast.ClassDef):
                self.classes[n.name] = n


class Checker:
    def __init__(self, modules: Dict[str, Module]):
        self.modules = modules
        self.problems: List[str] = []

    def report(self, mod: Module, node: ast.AST, msg: str) -> None:
        self.problems.append("%s:%d: %s" % (mod.path.relative_to(ROOT), getattr(node, "lineno", 0), msg))

    # -------------------------------------------------------------- undefined names
    def check_names(self, mod: Module) -> None:
        globals_declared = set()
        for n in ast.walk(mod.tree):
            if isinstance(n, ast.Global):
                globals_declared.update(n.names)
        module_bound = mod.top | globals_declared
        self._scope(mod, mod.tree, [("module", module_bound)])

    def _visit_expr_in_scope(self, mod: Module, expr: Optional[ast.AST], chain) -> None:
        if expr is None:
            return
        for n in ast.walk(expr):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                self._resolve(mod, n, chain)

    def _resolve(self, mod: Module, n: ast.Name, chain) -> None:
        name = n.id
        for i, (kind, bound) in enumerate(reversed(chain)):
            if kind == "class" and i != 0:
                continue
            if name in bound:
                return
        if name not in BUILTINS:
            self.report(mod, n, "undefined name %r" % name)

    def _scope(self, mod: Module, node: ast.AST, chain) -> None:
        for n in iter_scope(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                self._resolve(mod, n, chain)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in n.decorator_list:
                    self._visit_expr_in_scope(mod, d, chain)
                for d in list(n.args.defaults) + [x for x in n.args.kw_defaults if x is not None]:
                    self._visit_expr_in_scope(mod, d, chain)
                self._scope(mod, n, chain + [("function", bindings(n))])
            elif isinstance(n, ast.Lambda):
                for d in list(n.args.defaults) + [x for x in n.args.kw_defaults if x is not None]:
                    self._visit_expr_in_scope(mod, d, chain)
                self._scope(mod, n, chain + [("function", bindings(n))])
            elif isinstance(n, ast.ClassDef):
                for d in list(n.decorator_list) + list(n.bases) + [k.value for k in n.keywords]:
                    self._visit_expr_in_scope(mod, d, chain)
                self._scope(mod, n, chain + [("class", bindings(n))])
            elif isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                self._scope(mod, n, chain + [("function", bindings(n))])

    # -------------------------------------------------------------- imports, attributes, calls
    def project_module(self, name: str) -> Optional[Module]:
        return self.modules.get(name)

    def check_imports_and_calls(self, mod: Module) -> None:
        aliases: Dict[str, Module] = {}  # local name -> project module
        imported: Dict[str, Tuple[Module, str]] = {}  # local name -> (module, attribute)
        for n in ast.walk(mod.tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] in ("mo433", "tests") and a.asname:
                        m = self.project_module(a.name)
                        if m is None:
                            self.report(mod, n, "unknown project module %s" % a.name)
                        else:
                            aliases[a.asname] = m
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and n.module.split(".")[0] in ("mo433", "tests"):
                m = self.project_module(n.module)
                if m is None:
                    self.report(mod, n, "unknown project module %s" % n.module)
                    continue
                for a in n.names:
                    sub = self.project_module("%s.%s" % (n.module, a.name))
                    local = a.asname or a.name
                    if sub is not None:
                        aliases[local] = sub
                    elif a.name not in m.top:
                        self.report(mod, n, "%s does not define %r" % (n.module, a.name))
                    else:
                        imported[local] = (m, a.name)
        for n in ast.walk(mod.tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in aliases:
                m = aliases[n.value.id]
                if n.attr not in m.top and self.project_module("%s.%s" % (m.name, n.attr)) is None:
                    self.report(mod, n, "module %s has no attribute %r" % (m.name, n.attr))
            if isinstance(n, ast.Call):
                target = None
                if isinstance(n.func, ast.Name):
                    if n.func.id in imported:
                        m, attr = imported[n.func.id]
                        target = self._callee(m, attr)
                    elif n.func.id in mod.functions or n.func.id in mod.classes:
                        target = self._callee(mod, n.func.id)
                elif isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id in aliases:
                    target = self._callee(aliases[n.func.value.id], n.func.attr)
                if target is not None:
                    self._check_call(mod, n, target)

    def _callee(self, m: Module, name: str):
        if name in m.functions:
            return ("function", m.functions[name], name)
        if name in m.classes:
            cls = m.classes[name]
            for item in cls.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    return ("method", item, name)
            is_dataclass = any((isinstance(d, ast.Name) and d.id == "dataclass") or
                               (isinstance(d, ast.Call) and getattr(d.func, "id", None) == "dataclass")
                               for d in cls.decorator_list)
            if is_dataclass:
                return ("dataclass", cls, name)
        return None

    def _check_call(self, mod: Module, call: ast.Call, target) -> None:
        kind, node, name = target
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            return
        if kind == "dataclass":
            fields, required = [], set()
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    fields.append(item.target.id)
                    if item.value is None:
                        required.add(item.target.id)
            params, kwonly, vararg, kwarg = fields, [], False, False
        else:
            a = node.args
            params = [x.arg for x in list(getattr(a, "posonlyargs", [])) + list(a.args)]
            if kind == "method":
                params = params[1:]
            n_def = len(a.defaults)
            required = set(params[: len(params) - n_def] if n_def else params)
            kwonly = [x.arg for x in a.kwonlyargs]
            required |= {x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None}
            vararg, kwarg = a.vararg is not None, a.kwarg is not None
        if len(call.args) > len(params) and not vararg:
            self.report(mod, call, "%s() takes %d positional arguments, %d given" % (name, len(params), len(call.args)))
        given = set(params[: len(call.args)])
        for k in call.keywords:
            if k.arg not in params and k.arg not in kwonly and not kwarg:
                self.report(mod, call, "%s() got an unexpected keyword %r" % (name, k.arg))
            given.add(k.arg)
        missing = sorted(required - given)
        if missing:
            self.report(mod, call, "%s() missing required arguments %s" % (name, missing))


def main() -> int:
    problems: List[str] = []
    modules: Dict[str, Module] = {}
    for p in files():
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
            m = Module(p)
            modules[m.name] = m
        except SyntaxError as exc:
            problems.append("%s: syntax error: %s" % (p.relative_to(ROOT), exc))
    checker = Checker(modules)
    for m in modules.values():
        checker.check_names(m)
        checker.check_imports_and_calls(m)
    problems += checker.problems
    for line in problems:
        print(line)
    print("static_check: %d files, %d problems" % (len(modules), len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
