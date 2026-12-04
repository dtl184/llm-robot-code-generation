"""Static checks + restricted execution of LLM-written code.

This is a guard against mistakes, not a security sandbox: generated code runs
in-process. Execute against a simulator before letting it drive real hardware.
"""
from __future__ import annotations

import ast
import builtins
import linecache
import math
import traceback

from .primitives import Pose, PrimitiveError

SAFE_BUILTINS = {
    n: getattr(builtins, n)
    for n in [
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance",
        "len", "list", "max", "min", "print", "range", "reversed", "round", "set",
        "sorted", "str", "sum", "tuple", "zip", "ValueError", "RuntimeError", "Exception",
    ]
}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr",
                   "globals", "locals", "vars", "input", "breakpoint"}


class CodeRejected(ValueError):
    pass


def check_code(src: str, allowed_names: set[str], *, only_function_defs: bool = False) -> ast.Module:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise CodeRejected(f"syntax error: {e}") from e
    if only_function_defs and not all(isinstance(n, ast.FunctionDef) for n in tree.body):
        raise CodeRejected("tool source must contain only a single function definition")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise CodeRejected("imports are not allowed; use only the provided primitives and tools")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise CodeRejected(f"access to private attribute '{node.attr}' is not allowed")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_CALLS:
            raise CodeRejected(f"'{node.id}' is not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise CodeRejected("global/nonlocal are not allowed")
    # Unknown free names are almost always hallucinated primitives: catch them before running.
    defined = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    defined |= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    defined |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments)
                for a in n.args + n.kwonlyargs + n.posonlyargs + [x for x in (n.vararg, n.kwarg) if x]}
    defined |= {n.name for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.name}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    unknown = used - defined - allowed_names - set(SAFE_BUILTINS) - {"True", "False", "None"}
    if unknown:
        raise CodeRejected(f"unknown names (not a primitive, tool, or builtin): {sorted(unknown)}")
    return tree


def build_namespace(primitives: dict) -> dict:
    ns = {"__builtins__": SAFE_BUILTINS, "Pose": Pose, "PrimitiveError": PrimitiveError, "math": math}
    ns.update(primitives)
    return ns


def _compile(src: str, filename: str):
    # Register the source so tracebacks can show the offending line.
    linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
    return compile(src, filename, "exec")


def run(src: str, namespace: dict, filename: str = "<llm_program>") -> str | None:
    """Exec `src` in `namespace`. Returns None on success, else a short traceback."""
    try:
        exec(_compile(src, filename), namespace)
        return None
    except Exception as e:  # noqa: BLE001 - every failure is fed back to the LLM
        tb = traceback.extract_tb(e.__traceback__)
        frames = [f"  {f.filename} line {f.lineno} in {f.name}: {f.line}" for f in tb if f.filename.startswith("<llm")]
        return f"{type(e).__name__}: {e}\n" + "\n".join(frames)
