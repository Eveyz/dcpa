"""Safe AST-validated tool registry & sandbox executor for DCPA v6 O(1) Agent sessions.

Protocol parity (Red Line #2):
  - Compact single-line tool headers identical to `data/build_cap_toolcall.py` & `data/build_cap_agent_long.py`:
      `tool calc(expr: str) -> float : evaluate exact arithmetic expression`
  - Strict AST call parser (`ast.parse(..., mode='eval')`, root `ast.Call`, literal args/kwargs only):
      zero `eval()`, zero shell execution, zero path traversal outside `workspace_root`.
  - Formats observations via `utils.chat_protocol.format_tool_observation_after_suspend(obs)` so runtime
    injected byte streams are 100% bit-for-bit identical to training trajectories.
"""

from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import math
import operator
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from utils.chat_protocol import sanitize_raw_text


@dataclass(frozen=True)
class AgentToolSpec:
    name: str
    params: tuple[tuple[str, str], ...]
    ret_type: str
    desc: str
    handler: Callable[..., Any]

    def format_line(self) -> str:
        p_str = ", ".join(f"{k}: {t}" for k, t in self.params)
        return f"tool {self.name}({p_str}) -> {self.ret_type} : {sanitize_raw_text(self.desc).strip()}"


_SAFE_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 64 else (_ for _ in ()).throw(ValueError("exponent too large")),
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
}


def safe_calc(expr: str) -> float:
    """Evaluate a pure arithmetic expression via strict AST walker (zero Python eval)."""
    node = ast.parse(str(expr).strip(), mode="eval").body

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
            return float(_SAFE_BINOPS[type(n.op)](_eval(n.left), _eval(n.right)))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(n.op)](_eval(n.operand)))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _SAFE_MATH_FUNCS and not n.keywords:
            return float(_SAFE_MATH_FUNCS[n.func.id](*[_eval(a) for a in n.args]))
        raise ValueError(f"Unsupported arithmetic expression node: {type(n).__name__}")

    val = _eval(node)
    if not math.isfinite(val):
        raise ValueError("Non-finite arithmetic result")
    return round(val, 10)


_ALLOWED_PY_IMPORTS: frozenset[str] = frozenset(
    {
        "math",
        "statistics",
        "json",
        "re",
        "datetime",
        "collections",
        "itertools",
        "functools",
        "decimal",
        "fractions",
        "csv",
        "io",
        "hashlib",
        "random",
        "string",
        "heapq",
        "bisect",
    }
)
_BLOCKED_PY_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
    }
)


def _validate_safe_python_ast(code: str) -> None:
    """Strictly allow pure computation + whitelisted stdlib modules before running sandboxed Python."""
    if not code or len(code.encode("utf-8")) > 2048:
        raise ValueError("Python snippet must be non-empty and <= 2048 bytes")
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in _ALLOWED_PY_IMPORTS:
                    raise PermissionError(f"Import '{alias.name}' is not allowed in sandbox")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in _ALLOWED_PY_IMPORTS:
                raise PermissionError(f"Import from '{node.module}' is not allowed in sandbox")
        elif isinstance(node, ast.Name) and (node.id in _BLOCKED_PY_NAMES or node.id.startswith("__")):
            raise PermissionError(f"Identifier '{node.id}' is disallowed in sandbox")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise PermissionError(f"Dunder attribute '{node.attr}' is disallowed in sandbox")


def safe_run_python(code: str, *, timeout_sec: float = 2.5, max_out_bytes: int = 900) -> str:
    """Execute a pure-Python TIR snippet in an isolated timed subprocess and return stdout (or concise error)."""
    src = str(code).replace("\r\n", "\n").replace("\r", "\n")
    _validate_safe_python_ast(src)
    with tempfile.TemporaryDirectory(prefix="dcpa_pybox_") as tmp_dir:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", src],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=float(timeout_sec),
            env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
            check=False,
        )
    if proc.returncode != 0:
        err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
        tail = " | ".join(err_lines[-2:]) if err_lines else f"exit code {proc.returncode}"
        raise RuntimeError(tail[:300])
    out = sanitize_raw_text(proc.stdout).strip()
    if not out:
        return "(no stdout)"
    raw_b = out.encode("utf-8", errors="ignore")
    if len(raw_b) > max_out_bytes:
        return raw_b[:max_out_bytes].decode("utf-8", errors="ignore") + " ...[truncated]"
    return out


def _literal_from_ast(node: ast.AST) -> Any:
    """Convert a strictly literal AST node into a Python value (no arbitrary code execution)."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool, type(None))):
            return node.value
        raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _literal_from_ast(node.operand)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return +v if isinstance(node.op, ast.UAdd) else -v
        raise ValueError("Unary op requires numeric literal")
    if isinstance(node, (ast.List, ast.Tuple)):
        vals = [_literal_from_ast(e) for e in node.elts]
        return vals if isinstance(node, ast.List) else tuple(vals)
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                raise ValueError("Dict unpacking not allowed")
            out[_literal_from_ast(k)] = _literal_from_ast(v)
        return out
    raise ValueError(f"Disallowed argument AST node: {type(node).__name__}")


def parse_safe_tool_call(call_str: str) -> tuple[str, list[Any], dict[str, Any]]:
    """Parse `fn(arg1, key='val')` strictly into `(fn_name, args, kwargs)`."""
    src = sanitize_raw_text(call_str).strip()
    if not src or len(src) > 1024:
        raise ValueError("Empty or oversized tool call expression")
    tree = ast.parse(src, mode="eval")
    if not isinstance(tree.body, ast.Call):
        raise ValueError("Tool call root must be a function call")
    if not isinstance(tree.body.func, ast.Name):
        raise ValueError("Only direct top-level tool names are allowed")
    fn_name = tree.body.func.id
    if fn_name.startswith("_"):
        raise ValueError("Private/dunder tool names are disallowed")
    pos_args = [_literal_from_ast(a) for a in tree.body.args]
    kw_args: dict[str, Any] = {}
    for kw in tree.body.keywords:
        if kw.arg is None or kw.arg.startswith("_"):
            raise ValueError("Starred or private keyword arguments are disallowed")
        kw_args[kw.arg] = _literal_from_ast(kw.value)
    return fn_name, pos_args, kw_args


class AgentToolRegistry:
    """Dynamic registry of sandboxed tools bound to a DCPA v6 O(1) Agent session."""

    def __init__(self, *, max_obs_bytes: int = 1200) -> None:
        self._tools: dict[str, AgentToolSpec] = {}
        self.max_obs_bytes = int(max_obs_bytes)

    def register(
        self,
        name: str,
        params: tuple[tuple[str, str], ...],
        ret_type: str,
        desc: str,
        handler: Callable[..., Any],
    ) -> None:
        if not name.isidentifier() or name.startswith("_"):
            raise ValueError(f"Invalid tool name: {name!r}")
        self._tools[name] = AgentToolSpec(
            name=name,
            params=tuple(params),
            ret_type=str(ret_type),
            desc=str(desc),
            handler=handler,
        )

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def render_header(self) -> str:
        """Render compact single-line signatures matching `cap_toolcall` & `cap_agent_long`."""
        if not self._tools:
            return ""
        return "\n".join(spec.format_line() for spec in self._tools.values()) + "\n"

    def execute_call_str(self, call_str: str) -> tuple[bool, str]:
        """Parse and execute a single AST-validated tool call; never raises uncaught errors."""
        try:
            fn_name, pos_args, kw_args = parse_safe_tool_call(call_str)
            if fn_name not in self._tools:
                avail = ", ".join(sorted(self._tools))
                return False, f"Error: unknown tool '{fn_name}'. Available tools: {avail}"
            spec = self._tools[fn_name]
            res = spec.handler(*pos_args, **kw_args)
            if isinstance(res, str):
                text = res
            else:
                text = json.dumps(res, ensure_ascii=False, sort_keys=True)
            clean = sanitize_raw_text(text).strip()
            raw_b = clean.encode("utf-8", errors="ignore")
            if len(raw_b) > self.max_obs_bytes:
                clean = raw_b[: self.max_obs_bytes].decode("utf-8", errors="ignore") + " ...[truncated]"
            return True, clean
        except Exception as exc:
            return False, f"Error: {type(exc).__name__}: {sanitize_raw_text(str(exc)).strip()}"


def build_default_tool_registry(
    workspace_root: Optional[str | Path] = None,
    *,
    allow_writes: bool = False,
    allow_python: bool = True,
    max_obs_bytes: int = 1200,
) -> AgentToolRegistry:
    """Create the default workspace-jailed DCPA v6 Agent tool registry."""
    root = Path(workspace_root).resolve() if workspace_root is not None else Path.cwd().resolve()
    reg = AgentToolRegistry(max_obs_bytes=max_obs_bytes)

    def _resolve_safe(rel_path: str) -> Path:
        p = (root / str(rel_path).lstrip("/")).resolve()
        if p != root and root not in p.parents:
            raise PermissionError(f"Path escapes workspace root: {rel_path}")
        return p

    def _list_files(path: str = ".") -> list[str]:
        target = _resolve_safe(path)
        if not target.is_dir():
            raise FileNotFoundError(f"Not a directory: {path}")
        entries: list[str] = []
        for child in sorted(target.iterdir()):
            if child.name.startswith("."):
                continue
            rel = str(child.relative_to(root))
            entries.append(rel + ("/" if child.is_dir() else ""))
            if len(entries) >= 40:
                break
        return entries

    def _read_file_span(path: str, start: int = 1, end: int = 40) -> str:
        target = _resolve_safe(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        s = max(1, int(start))
        e = max(s, min(s + 80, int(end)))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        out = [f"{ln_no}: {lines[ln_no - 1]}" for ln_no in range(s, min(e, len(lines)) + 1)]
        return "\n".join(out) if out else "(empty range)"

    def _grep_repo(query: str, path: str = ".") -> list[str]:
        q = str(query)
        if not q:
            raise ValueError("Empty grep query")
        target = _resolve_safe(path)
        matches: list[str] = []
        files = [target] if target.is_file() else sorted(target.rglob("*"))
        for f in files:
            if not f.is_file() or any(part.startswith(".") for part in f.relative_to(root).parts):
                continue
            if f.stat().st_size > 512 * 1024:
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except Exception:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if q in line:
                    matches.append(f"{f.relative_to(root)}:{idx}: {line.strip()[:120]}")
                    if len(matches) >= 12:
                        return matches
        return matches

    def _write_patch(path: str, old: str, new: str) -> str:
        if not allow_writes:
            raise PermissionError("write_patch disabled (launch with allow_writes=True to permit file edits)")
        target = _resolve_safe(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        body = target.read_text(encoding="utf-8")
        cnt = body.count(str(old))
        if cnt != 1:
            raise ValueError(f"Expected exactly 1 match for old snippet in {path}, found {cnt}")
        target.write_text(body.replace(str(old), str(new), 1), encoding="utf-8")
        return f"patched {path} (1 occurrence replaced)"

    def _now_utc() -> str:
        return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()

    def _word_char_count(text: str) -> dict[str, int]:
        s = str(text)
        return {"words": len(s.split()), "chars": len(s), "utf8_bytes": len(s.encode("utf-8"))}

    def _date_diff_days(start: str, end: str) -> int:
        d1 = _dt.date.fromisoformat(str(start).strip())
        d2 = _dt.date.fromisoformat(str(end).strip())
        return int((d2 - d1).days)

    def _unit_convert(value: float, src: str, dst: str) -> float:
        v = float(value)
        s, d = str(src).strip().lower(), str(dst).strip().lower()
        if s == d:
            return round(v, 6)
        if (s, d) == ("c", "f"):
            return round(v * 9.0 / 5.0 + 32.0, 6)
        if (s, d) == ("f", "c"):
            return round((v - 32.0) * 5.0 / 9.0, 6)
        factors_m = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "km": 1e3, "in": 0.0254, "ft": 0.3048, "mi": 1609.344}
        if s in factors_m and d in factors_m:
            return round(v * factors_m[s] / factors_m[d], 6)
        factors_g = {"g": 1.0, "kg": 1e3, "lb": 453.59237, "oz": 28.349523125}
        if s in factors_g and d in factors_g:
            return round(v * factors_g[s] / factors_g[d], 6)
        raise ValueError(f"Unsupported unit conversion: {src} -> {dst}")

    def _hash_digest(algo: str, payload: str) -> str:
        a = str(algo).strip().lower()
        if a not in ("sha256", "sha1", "md5", "blake2b"):
            raise ValueError(f"Unsupported digest algorithm: {algo}")
        h = hashlib.new(a)
        h.update(str(payload).encode("utf-8"))
        return h.hexdigest()

    reg.register("calc", (("expr", "str"),), "float", "evaluate exact math expression", safe_calc)
    reg.register("now_utc", (), "str", "return current UTC ISO timestamp", _now_utc)
    reg.register("list_files", (("path", "str"),), "list", "list files in workspace directory", _list_files)
    reg.register(
        "read_file_span",
        (("path", "str"), ("start", "int"), ("end", "int")),
        "str",
        "read line range from file",
        _read_file_span,
    )
    reg.register("grep_repo", (("query", "str"), ("path", "str")), "list", "search matching lines in repo", _grep_repo)
    reg.register("word_char_count", (("text", "str"),), "dict", "count words chars and utf8 bytes", _word_char_count)
    reg.register("date_diff_days", (("start", "str"), ("end", "str")), "int", "calendar days between ISO dates", _date_diff_days)
    reg.register(
        "unit_convert",
        (("value", "float"), ("src", "str"), ("dst", "str")),
        "float",
        "convert physical unit value",
        _unit_convert,
    )
    reg.register("hash_digest", (("algo", "str"), ("payload", "str")), "str", "compute hex cryptographic digest", _hash_digest)
    if allow_python:
        reg.register(
            "run_python",
            (("code", "str"),),
            "str",
            "execute pure python snippet in sandbox and return stdout",
            safe_run_python,
        )
    if allow_writes:
        reg.register(
            "write_patch",
            (("path", "str"), ("old", "str"), ("new", "str")),
            "str",
            "apply exact single-match replacement patch",
            _write_patch,
        )
    return reg


__all__ = [
    "AgentToolSpec",
    "AgentToolRegistry",
    "safe_calc",
    "safe_run_python",
    "parse_safe_tool_call",
    "build_default_tool_registry",
]
