from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


REQUIRED_ENV = ("DASHSCOPE_API_KEY", "VLM_MODEL", "VLM_MODEL_STRONG")


def load_env(env_path: Path) -> None:
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ[key.strip()] = value.strip().strip('"').strip("'")


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/run_with_env.py <script.py> [args...]")
    load_env(Path.home() / "pengyue/.env")
    missing = [key for key in REQUIRED_ENV if not os.environ.get(key)]
    if missing:
        raise SystemExit(f"missing required environment variables: {', '.join(missing)}")
    completed = subprocess.run([sys.executable, *sys.argv[1:]], check=False)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
