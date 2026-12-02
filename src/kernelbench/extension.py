"""Private-cache builder for C++/MUSA device extension submissions."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .candidate import CandidateSubmission

_SCHEMA_VERSION = 2
_SECRET_NAME = re.compile(
    r"(?:^|_)(?:API_KEY|API_BASE|BASE_URL|KEY|TOKEN|SECRET|ACCESS_KEY|PASSWORD|CREDENTIAL|ENV_FILE)(?:_|$)",
    re.IGNORECASE,
)


class ExtensionBuildError(RuntimeError):
    def __init__(self, message: str, *, failure_type: str, log_path: Path | None = None):
        super().__init__(message)
        self.failure_type = failure_type
        self.failure_stage = "compile"
        self.log_path = log_path


@dataclass(frozen=True)
class BuildArtifact:
    module_name: str
    library_path: Path
    cache_key: str
    log_path: Path
    cached: bool
    runtime: dict

    def as_dict(self) -> dict:
        return {
            "module_name": self.module_name,
            "library_path": str(self.library_path),
            "cache_key": self.cache_key,
            "log_path": str(self.log_path),
            "cached": self.cached,
            "runtime": self.runtime,
        }


def _flags(values, name: str) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{name} must be a list or tuple of strings")
    normalized = []
    for value in values:
        if not isinstance(value, str) or not value or "\x00" in value or "\n" in value or "\r" in value:
            raise ValueError(f"{name} entries must be non-empty single-line strings")
        normalized.append(value)
    if len(normalized) > 64:
        raise ValueError(f"{name} may contain at most 64 entries")
    return tuple(normalized)


def scrubbed_environment(cache_root: Path, max_jobs: int) -> dict[str, str]:
    """Copy the runtime environment while removing credential-like variables."""
    env = {key: value for key, value in os.environ.items() if not _SECRET_NAME.search(key)}
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        MAX_JOBS=str(max_jobs),
        TORCH_EXTENSIONS_DIR=str(cache_root / "torch_extensions"),
    )
    return env


def runtime_fingerprint() -> dict:
    try:
        import torch
        import torch_musa
        from torch_musa.utils.musa_extension import _get_musa_arch
    except Exception as exc:
        raise ExtensionBuildError(f"Torch-MUSA extension toolchain is unavailable: {exc}",
                                  failure_type="musa_toolchain_unavailable") from exc
    if not torch.musa.is_available():
        raise ExtensionBuildError("Torch-MUSA reports no available device", failure_type="musa_device_unavailable")
    torch.musa.set_device(0)
    mcc = shutil.which("mcc")
    if not mcc:
        musa_home = os.environ.get("MUSA_HOME")
        candidate = Path(musa_home) / "bin/mcc" if musa_home else None
        mcc = str(candidate) if candidate and candidate.is_file() else None
    if not mcc:
        raise ExtensionBuildError("mcc was not found in PATH or MUSA_HOME", failure_type="musa_toolchain_unavailable")
    try:
        completed = subprocess.run([mcc, "--version"], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExtensionBuildError(f"Unable to query mcc: {exc}", failure_type="musa_toolchain_unavailable") from exc
    if completed.returncode:
        raise ExtensionBuildError(f"mcc --version failed: {completed.stderr[-2000:]}",
                                  failure_type="musa_toolchain_unavailable")
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_musa": getattr(torch_musa, "__version__", importlib.metadata.version("torch_musa")),
        "device_name": torch.musa.get_device_name(0),
        "device_arch": f"mp_{int(_get_musa_arch())}",
        "mcc": (completed.stdout + completed.stderr).strip()[:2000],
    }


def extension_cache_key(candidate: CandidateSubmission, runtime: dict, *,
                        cxx_flags=(), musa_flags=(), link_flags=()) -> str:
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "candidate_sha256": candidate.source_sha256,
        "cpp_source_sha256": hashlib.sha256(candidate.cpp_source.encode()).hexdigest(),
        "device_source_sha256": hashlib.sha256(candidate.device_source.encode()).hexdigest(),
        "functions": list(candidate.functions),
        "runtime": runtime,
        "cxx_flags": list(_flags(cxx_flags, "cxx_flags")),
        "musa_flags": list(_flags(musa_flags, "musa_flags")),
        "link_flags": list(_flags(link_flags, "link_flags")),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _cache_hit(entry: Path, key: str, runtime: dict):
    manifest_path = entry / "build.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        library = entry / "lib" / manifest["library_name"]
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        if (manifest.get("cache_key") != key or manifest.get("runtime") != runtime
                or digest != manifest.get("library_sha256") or not library.is_file()):
            return None
        return BuildArtifact(manifest["module_name"], library, key, entry / "build.log", True, runtime)
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return None


def _setup_source(module_name: str, cxx_flags: tuple[str, ...], musa_flags: tuple[str, ...],
                  link_flags: tuple[str, ...]) -> str:
    return f'''from setuptools import setup
from torch_musa.utils.musa_extension import MUSAExtension, BuildExtension

setup(
    name="{module_name}",
    ext_modules=[MUSAExtension(
        name="{module_name}",
        sources=["candidate_binding.cpp", "candidate_device.mu"],
        extra_compile_args={{"cxx": {list(cxx_flags)!r}, "mcc": {list(musa_flags)!r}}},
        extra_link_args={list(link_flags)!r},
    )],
    cmdclass={{"build_ext": BuildExtension.with_options(use_ninja=True)}},
)
'''


def _run_build(command: list[str], *, cwd: Path, env: dict, log_path: Path, timeout: float) -> dict:
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            return {"returncode": process.wait(timeout=timeout), "timed_out": False}
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            return {"returncode": process.returncode, "timed_out": True}


def build_extension(candidate: CandidateSubmission, cache_root: str | Path, *, timeout: float = 900,
                    max_jobs: int = 2, cxx_flags=(), musa_flags=(), link_flags=()) -> BuildArtifact:
    """Compile once into a content-addressed cache; never installs system-wide."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if max_jobs < 1:
        raise ValueError("max_jobs must be positive")
    cxx_flags = _flags(cxx_flags, "cxx_flags")
    musa_flags = _flags(musa_flags, "musa_flags")
    link_flags = _flags(link_flags, "link_flags")
    runtime = runtime_fingerprint()
    key = extension_cache_key(candidate, runtime, cxx_flags=cxx_flags, musa_flags=musa_flags, link_flags=link_flags)
    module_name = f"kernelbench_musa_{key[:20]}"
    root = Path(cache_root).resolve()
    entry = root / key
    (root / "locks").mkdir(parents=True, exist_ok=True)
    entry.mkdir(parents=True, exist_ok=True)
    lock_path = root / "locks" / f"{key}.lock"
    with lock_path.open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        cached = _cache_hit(entry, key, runtime)
        if cached is not None:
            return cached

        attempts = entry / "attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        attempt = attempts / f"{time.time_ns()}-{os.getpid()}"
        attempt.mkdir()
        (attempt / "candidate_binding.cpp").write_text(candidate.cpp_source, encoding="utf-8")
        (attempt / "candidate_device.mu").write_text(candidate.device_source, encoding="utf-8")
        setup_path = attempt / "setup.py"
        setup_path.write_text(_setup_source(module_name, cxx_flags, musa_flags, link_flags), encoding="utf-8")
        output_lib = attempt / "lib"
        output_tmp = attempt / "build"
        output_lib.mkdir()
        command = [sys.executable, str(setup_path), "build_ext", "--build-lib", str(output_lib),
                   "--build-temp", str(output_tmp)]
        env = scrubbed_environment(root, max_jobs)
        log_path = entry / "build.log"
        outcome = _run_build(command, cwd=attempt, env=env, log_path=log_path, timeout=timeout)
        if outcome["timed_out"]:
            raise ExtensionBuildError(f"MUSA extension build exceeded {timeout:g}s; see {log_path}",
                                      failure_type="musa_extension_build_timeout", log_path=log_path)
        if outcome["returncode"] != 0:
            tail = log_path.read_text(errors="replace")[-3000:]
            raise ExtensionBuildError(f"MUSA extension build failed (exit {outcome['returncode']}); see {log_path}\n{tail}",
                                      failure_type="musa_extension_build_error", log_path=log_path)
        libraries = sorted(output_lib.glob(module_name + "*.so"))
        if len(libraries) != 1 or libraries[0].stat().st_size == 0:
            raise ExtensionBuildError(f"Build did not produce exactly one non-empty extension .so; see {log_path}",
                                      failure_type="musa_extension_artifact_error", log_path=log_path)

        final_lib_dir = entry / "lib"
        final_lib_dir.mkdir(exist_ok=True)
        final_library = final_lib_dir / libraries[0].name
        temporary_library = final_lib_dir / (libraries[0].name + ".tmp")
        shutil.copy2(libraries[0], temporary_library)
        temporary_library.replace(final_library)
        manifest = {
            "schema_version": _SCHEMA_VERSION,
            "cache_key": key,
            "module_name": module_name,
            "library_name": final_library.name,
            "library_sha256": hashlib.sha256(final_library.read_bytes()).hexdigest(),
            "candidate_sha256": candidate.source_sha256,
            "runtime": runtime,
            "compile_options": {"cxx_flags": list(cxx_flags), "musa_flags": list(musa_flags),
                                "link_flags": list(link_flags), "max_jobs": max_jobs},
        }
        _atomic_json(entry / "build.json", manifest)
        return BuildArtifact(module_name, final_library, key, log_path, False, runtime)


def load_extension(artifact: BuildArtifact):
    """Load a cached extension under the init symbol used at build time."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(artifact.module_name, artifact.library_path)
    if spec is None or spec.loader is None:
        raise ExtensionBuildError(f"Cannot create an extension loader for {artifact.library_path}",
                                  failure_type="musa_extension_load_error", log_path=artifact.log_path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ExtensionBuildError(f"Unable to load MUSA extension: {exc}",
                                  failure_type="musa_extension_load_error", log_path=artifact.log_path) from exc
    return module
