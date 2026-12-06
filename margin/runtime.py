"""Runtime pinning, environment discovery, and backend guards for MARGIN v2."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

from margin import ELODIN_RELEASE, UPSTREAM_COMMIT

REPO_ROOT = Path(__file__).resolve().parent.parent


class IncompatibleRuntimeError(RuntimeError):
    """Raised when runtime, backend, or host configuration violates the v2 contract."""


def find_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "margin").is_dir():
            return candidate
    return REPO_ROOT


def resolve_tool_binary(name: str, repo_root: Path | None = None) -> Path:
    root = repo_root or REPO_ROOT
    env_key = "ELODIN_DB_BIN" if name == "elodin-db" else "ELODIN_BIN"
    env_override = os.environ.get(env_key)
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if p.is_file():
            return p
        raise IncompatibleRuntimeError(f"{env_key} points to missing binary: {p}")

    local_bin = root / ".tools" / "bin" / name
    if local_bin.is_file():
        return local_bin

    found = shutil.which(name)
    if found:
        return Path(found).resolve()

    raise IncompatibleRuntimeError(
        f"Required Elodin binary '{name}' (v{ELODIN_RELEASE}) not found in "
        f"{local_bin} or PATH."
    )


def allocate_port_block(count: int = 4, host: str = "127.0.0.1") -> int:
    """Find `count` consecutive available TCP ports on `host` (for db, assets, gRPC)."""
    import random

    rng = random.SystemRandom()
    for _ in range(200):
        base = rng.randrange(30000, 60000, count)
        sockets: list[socket.socket] = []
        ok = True
        try:
            for offset in range(count):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, base + offset))
                sockets.append(s)
        except OSError:
            ok = False
        finally:
            for s in sockets:
                s.close()
        if ok:
            return base
    raise IncompatibleRuntimeError(f"Unable to allocate {count} consecutive free ports on {host}")


def ensure_cranelift_backend(env: dict[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    override = source.get("ELODIN_BACKEND", "").strip()
    if override and override != "cranelift":
        raise IncompatibleRuntimeError(
            f"Unsupported ELODIN_BACKEND={override!r}; MARGIN v2 requires 'cranelift'."
        )
    return "cranelift"


def _read_version_output(binary: Path) -> str:
    proc = subprocess.run(
        [str(binary), "--version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    out = (proc.stdout or proc.stderr).strip()
    if not out:
        raise IncompatibleRuntimeError(f"Empty --version output from {binary}")
    return out


def compute_lock_sha256(repo_root: Path | None = None) -> str:
    root = repo_root or REPO_ROOT
    lock_path = root / "uv.lock"
    if not lock_path.is_file():
        raise IncompatibleRuntimeError(f"Missing committed lockfile: {lock_path}")
    return hashlib.sha256(lock_path.read_bytes()).hexdigest()


def git_source_identity(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or REPO_ROOT
    commit = "uncommitted"
    dirty = True
    try:
        rev = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if rev.returncode == 0:
            candidate = rev.stdout.strip()
            if len(candidate) == 40 and all(c in "0123456789abcdef" for c in candidate):
                commit = candidate
        st = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except Exception:
        pass
    return {
        "implementation_commit": commit,
        "dirty": dirty,
        "upstream_commit": UPSTREAM_COMMIT,
    }


def collect_environment(
    repo_root: Path | None = None,
    *,
    strict_pin: bool = True,
) -> dict[str, Any]:
    """Collect and validate the pinned v0.22.0 environment record."""
    root = repo_root or REPO_ROOT
    backend = ensure_cranelift_backend()

    py_ver = platform.python_version()
    if strict_pin and sys.version_info < (3, 13):
        raise IncompatibleRuntimeError(f"Python >=3.13 required; found {py_ver}")

    sdk_ver = importlib.metadata.version("elodin")
    cli_bin = resolve_tool_binary("elodin", root)
    db_bin = resolve_tool_binary("elodin-db", root)
    cli_ver = _read_version_output(cli_bin)
    db_ver = _read_version_output(db_bin)

    if strict_pin:
        if not sdk_ver.startswith(ELODIN_RELEASE):
            raise IncompatibleRuntimeError(
                f"Expected Elodin SDK {ELODIN_RELEASE}, found {sdk_ver}"
            )
        if ELODIN_RELEASE not in cli_ver:
            raise IncompatibleRuntimeError(
                f"Expected Elodin CLI {ELODIN_RELEASE}, found {cli_ver!r}"
            )
        if ELODIN_RELEASE not in db_ver:
            raise IncompatibleRuntimeError(
                f"Expected elodin-db {ELODIN_RELEASE}, found {db_ver!r}"
            )

    lock_sha = compute_lock_sha256(root)
    return {
        "python": py_ver,
        "platform": f"{platform.system()}-{platform.release()}",
        "architecture": platform.machine(),
        "sdk": sdk_ver,
        "cli": cli_ver,
        "db": db_ver,
        "backend": backend,
        "lock_sha256": lock_sha,
    }


def collect_full_environment_record(repo_root: Path | None = None) -> dict[str, Any]:
    """Extended untracked environment.json with dependency versions and binary paths."""
    root = repo_root or REPO_ROOT
    env = collect_environment(root, strict_pin=True)
    deps: dict[str, str] = {}
    for pkg in ("elodin", "numpy", "jax", "jaxlib", "scipy", "pytest", "jsonschema"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        **env,
        "elodin_release": ELODIN_RELEASE,
        "upstream_commit": UPSTREAM_COMMIT,
        "os_version": platform.platform(),
        "dependencies": deps,
        "binaries": {
            "elodin": str(resolve_tool_binary("elodin", root)),
            "elodin_db": str(resolve_tool_binary("elodin-db", root)),
        },
    }


def write_environment_json(dest: Path | None = None, repo_root: Path | None = None) -> Path:
    root = repo_root or REPO_ROOT
    out_path = dest or (root / "environment.json")
    record = collect_full_environment_record(root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path
