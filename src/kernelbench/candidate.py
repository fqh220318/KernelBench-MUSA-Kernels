"""Static contract for a single-file KernelBench-MUSA candidate."""
from __future__ import annotations
import ast
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_CANDIDATE_BYTES = 512 * 1024
MAX_EXTENSION_SOURCE_BYTES = 512 * 1024
_REQUIRED = ("MUSA_CPP_SRC", "MUSA_DEVICE_SRC", "MUSA_FUNCTIONS")
_FORBIDDEN_IMPORTS = {"ctypes", "multiprocessing", "os", "pathlib", "pty", "requests", "shutil", "socket", "subprocess", "sys", "urllib"}
_FORBIDDEN_CALLS = {"__import__", "compile", "eval", "exec", "open"}
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

class CandidateValidationError(ValueError):
    """The submitted source does not match the candidate contract."""

@dataclass(frozen=True)
class CandidateSubmission:
    source_path: Path | None
    source_text: str
    source_sha256: str
    cpp_source: str
    device_source: str
    functions: tuple[str, ...]

def _assigned_name(node: ast.stmt) -> str | None:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None

def _check_python_policy(tree: ast.Module) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                root = name.split(".", 1)[0]
                if root in _FORBIDDEN_IMPORTS:
                    raise CandidateValidationError(f"Candidate import is not allowed: {root}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
            raise CandidateValidationError(f"Candidate call is not allowed: {node.func.id}")
    for statement in tree.body:
        if isinstance(statement, ast.Expr) and not (
            isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)
        ):
            raise CandidateValidationError("Module-level expressions are not allowed")

def parse_candidate_source(source: str, source_path: str | Path | None = None) -> CandidateSubmission:
    """Validate declarations and custom-op calls without importing candidate Python."""
    if not isinstance(source, str):
        raise CandidateValidationError("Candidate source must be text")
    encoded = source.encode("utf-8")
    if len(encoded) > MAX_CANDIDATE_BYTES:
        raise CandidateValidationError(f"Candidate exceeds {MAX_CANDIDATE_BYTES} bytes")
    try:
        tree = ast.parse(source, filename=str(source_path or "<candidate>"))
    except SyntaxError as exc:
        raise CandidateValidationError(f"Candidate Python syntax error: {exc}") from exc
    _check_python_policy(tree)

    values: dict[str, Any] = {}
    for statement in tree.body:
        name = _assigned_name(statement)
        if name not in _REQUIRED:
            continue
        if name in values:
            raise CandidateValidationError(f"Duplicate candidate declaration: {name}")
        try:
            values[name] = ast.literal_eval(statement.value)
        except (ValueError, TypeError) as exc:
            raise CandidateValidationError(f"{name} must be a literal value") from exc
    missing = [name for name in _REQUIRED if name not in values]
    if missing:
        raise CandidateValidationError("Missing candidate declarations: " + ", ".join(missing))

    cpp_source, device_source, functions = (values[name] for name in _REQUIRED)
    if not isinstance(cpp_source, str) or not isinstance(device_source, str):
        raise CandidateValidationError("MUSA_CPP_SRC and MUSA_DEVICE_SRC must be strings")
    if not cpp_source.strip() or not device_source.strip():
        raise CandidateValidationError("MUSA C++ and device source must not be empty")
    if max(len(cpp_source.encode()), len(device_source.encode())) > MAX_EXTENSION_SOURCE_BYTES:
        raise CandidateValidationError(f"Each extension source must be at most {MAX_EXTENSION_SOURCE_BYTES} bytes")
    if not isinstance(functions, (tuple, list)) or not functions:
        raise CandidateValidationError("MUSA_FUNCTIONS must be a non-empty list of names")
    if any(not isinstance(name, str) or not _IDENTIFIER.fullmatch(name) for name in functions):
        raise CandidateValidationError("MUSA_FUNCTIONS entries must be valid identifiers")
    if len(set(functions)) != len(functions):
        raise CandidateValidationError("MUSA_FUNCTIONS must not contain duplicates")
    if "PYBIND11_MODULE(TORCH_EXTENSION_NAME" not in cpp_source:
        raise CandidateValidationError("MUSA_CPP_SRC must register PYBIND11_MODULE(TORCH_EXTENSION_NAME, ...)")
    for name in functions:
        if not re.search(rf"\.def\s*\(\s*['\"]{re.escape(name)}['\"]", cpp_source):
            raise CandidateValidationError(f"MUSA_CPP_SRC does not export function {name!r}")

    model_class = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelNew"), None)
    if model_class is None:
        raise CandidateValidationError("Candidate must define class ModelNew")
    forward = next((n for n in model_class.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "forward"), None)
    if forward is None:
        raise CandidateValidationError("ModelNew must define forward")
    called = set()
    for node in ast.walk(forward):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            target = node.func.value
            if isinstance(target, ast.Name) and target.id == "MUSA_EXTENSION":
                called.add(node.func.attr)
    if not called:
        raise CandidateValidationError("ModelNew.forward must call an exported function on MUSA_EXTENSION")
    unknown, unused = called - set(functions), set(functions) - called
    if unknown:
        raise CandidateValidationError("ModelNew.forward calls undeclared functions: " + ", ".join(sorted(unknown)))
    if unused:
        raise CandidateValidationError("MUSA_FUNCTIONS has functions unused by forward: " + ", ".join(sorted(unused)))

    path = Path(source_path).resolve() if source_path is not None else None
    return CandidateSubmission(path, source, hashlib.sha256(encoded).hexdigest(), cpp_source, device_source, tuple(functions))

def load_candidate(path: str | Path) -> CandidateSubmission:
    path = Path(path).resolve()
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise CandidateValidationError(f"Cannot read candidate {path}: {exc}") from exc
    return parse_candidate_source(source, path)
