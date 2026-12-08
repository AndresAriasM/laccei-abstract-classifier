"""Load config/params.yaml and resolve project paths.

Raw-data locations come from the LACCEI_RAW_DIR environment variable (or a local, git-ignored .env file),
so no machine-specific path is stored in the repository.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


@lru_cache(maxsize=1)
def params() -> dict:
    _load_dotenv()
    with (ROOT / "config" / "params.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _expand(value: str) -> str:
    out = os.path.expandvars(value)
    if "${" in out:
        raise RuntimeError(f"unset environment variable in path {value!r}: set LACCEI_RAW_DIR (see .env.example)")
    return out


def path(key: str) -> Path:
    p = Path(_expand(params()["paths"][key]))
    return p if p.is_absolute() else ROOT / p


def raw_metadata_glob() -> str:
    return _expand(params()["paths"]["raw_metadata_glob"])
