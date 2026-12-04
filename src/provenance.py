"""Provenance of local runs. No raw customer records are logged."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "outputs/development"
LOG = ROOT / "outputs/logs"
PACKAGES = ["scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl", "matplotlib", "xgboost"]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)

def provenance():
    from .data import validate_sources
    def git(*args):
        proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        return proc.stdout.strip() if proc.returncode == 0 else None
    from importlib.metadata import PackageNotFoundError
    packages = {}
    for p in PACKAGES:
        try:
            packages[p] = version(p)
        except PackageNotFoundError:
            packages[p] = None
    return {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.orig_argv,
            "python": sys.version, "executable": sys.executable, "system": platform.platform(),
            "logical_cpus": os.cpu_count(), "packages": packages, "seed": 42,
            "git_commit": git("rev-parse", "HEAD"), "tracked_changes": git("status","--short","--untracked-files=no"),
            "source_sha256": {p.name:digest(p) for p in sorted((ROOT/"src").glob("*.py"))},
            "config_sha256": digest(ROOT/"configs/protocol.json"), **validate_sources()}
