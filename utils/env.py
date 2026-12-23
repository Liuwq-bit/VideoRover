"""Load VideoRover settings independently of the launch directory."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=None)
def load_env_file(path: str | None = None) -> None:
    """Shell values take precedence over the selected file and repository defaults."""
    override = path or os.getenv("VIDEOROVER_ENV_FILE")
    default = ROOT / ".env"
    files = [Path(override).expanduser(), default] if override else [default]
    for file in files:
        if file == default and not file.exists():
            continue
        with file.open(encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                key, sep, value = line.removeprefix("export ").partition("=")
                if not sep or not key.strip():
                    continue
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                    value = value[1:-1]
                os.environ.setdefault(key.strip(), value)
