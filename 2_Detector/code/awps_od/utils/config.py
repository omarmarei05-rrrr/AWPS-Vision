"""Project root discovery, .env loading and path/config resolution.

Every path used by the project comes from ``config/paths.yaml`` resolved here, so the same code
runs on the Windows laptop and on Colab. Nothing in the repository hard-codes an absolute path.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_MARKER = Path("config") / "paths.yaml"
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default: this file) to the folder containing config/paths.yaml."""
    env_root = os.environ.get("AWPS_OD_ROOT")
    if env_root:
        return Path(env_root).resolve()
    here = (start or Path(__file__)).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / _MARKER).is_file():
            return candidate
    raise FileNotFoundError(f"Could not find {_MARKER} above {here}; set AWPS_OD_ROOT.")


PROJECT_ROOT = find_project_root()


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env reader. Existing environment variables always win (Colab overrides)."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _expand(value: str) -> str:
    def repl(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        val = os.environ.get(name, "")
        if val:
            return val
        if default is not None:
            return default
        raise KeyError(f"Environment variable {name} is required (set it in .env).")

    return _VAR.sub(repl, value)


def resolve_path(value: str | Path) -> Path:
    """Expand ${VAR} and make relative paths relative to the project root."""
    p = Path(_expand(str(value)))
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@lru_cache(maxsize=None)
def paths() -> dict[str, Path]:
    """All entries of config/paths.yaml as absolute Paths."""
    load_dotenv()
    raw = yaml.safe_load((PROJECT_ROOT / _MARKER).read_text(encoding="utf-8"))
    return {k: resolve_path(v) for k, v in raw.items()}


def path(key: str) -> Path:
    return paths()[key]


def load_yaml(p: str | Path) -> Any:
    return yaml.safe_load(resolve_path(p).read_text(encoding="utf-8"))


def rel(p: Path) -> str:
    """Path relative to the project root when possible (for manifests/reports), POSIX style."""
    try:
        return Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def load_profile(name: str) -> dict:
    return load_yaml(PROJECT_ROOT / "config" / "profiles" / f"{name}.yaml")
