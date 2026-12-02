#!/usr/bin/env python3
"""
Cross-platform launcher for CausalTwin (Windows, macOS, Linux).
Usage:
  python start.py          # Build frontend if missing and serve UI + API on http://127.0.0.1:8000
  python start.py --build  # Force rebuild frontend bundle before serving
  python start.py --dev    # Launch FastAPI reload backend (:8000) + Vite dev server (:5173)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"
DIST_DIR = FRONTEND_DIR / "dist"


def find_python() -> str:
    win_venv = ROOT / ".venv" / "Scripts" / "python.exe"
    unix_venv = ROOT / ".venv" / "bin" / "python"
    if win_venv.exists():
        return str(win_venv)
    if unix_venv.exists():
        return str(unix_venv)
    return sys.executable


def find_npm() -> str:
    npm_cmd = shutil.which("npm.cmd") if os.name == "nt" else shutil.which("npm")
    return npm_cmd or "npm"


def ensure_frontend_built(force: bool = False) -> None:
    if not force and (DIST_DIR / "index.html").exists():
        return
    print("[CausalTwin] Building frontend bundle (npm run build)...")
    npm = find_npm()
    if not (FRONTEND_DIR / "node_modules").exists():
        subprocess.run([npm, "install"], cwd=str(FRONTEND_DIR), check=True)
    subprocess.run([npm, "run", "build"], cwd=str(FRONTEND_DIR), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-platform CausalTwin launcher")
    parser.add_argument("--dev", action="store_true", help="Run Vite dev server + FastAPI reload")
    parser.add_argument("--build", action="store_true", help="Force rebuild frontend/dist before serving")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    py = find_python()
    npm = find_npm()

    if args.dev:
        print(f"[CausalTwin] Dev mode starting: Backend http://{args.host}:{args.port} | UI http://localhost:5173")
        be = subprocess.Popen(
            [py, "-m", "uvicorn", "app.main:app", "--reload", "--host", args.host, "--port", str(args.port)],
            cwd=str(BACKEND_DIR),
        )
        fe = subprocess.Popen([npm, "run", "dev"], cwd=str(FRONTEND_DIR))
        try:
            be.wait()
        except KeyboardInterrupt:
            be.terminate()
            fe.terminate()
        return

    ensure_frontend_built(force=args.build)
    print(f"[CausalTwin] Unified UI + API running at http://{args.host}:{args.port}")
    subprocess.run(
        [py, "-m", "uvicorn", "app.main:app", "--host", args.host, "--port", str(args.port)],
        cwd=str(BACKEND_DIR),
        check=True,
    )


def clean_artifacts() -> None:
    """Remove build and cache directories for clean repository / archive packaging."""
    removed: list[str] = []
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
        removed.append(str(DIST_DIR.relative_to(ROOT)))
    for pattern in ("__pycache__", ".pytest_cache", ".mypy_cache"):
        for d in ROOT.rglob(pattern):
            if ".venv" in d.parts or "node_modules" in d.parts:
                continue
            if d.is_dir():
                shutil.rmtree(d)
                removed.append(str(d.relative_to(ROOT)))
    print(f"[CausalTwin] Cleaned {len(removed)} build/cache folder(s).")


if __name__ == "__main__":
    if "--clean" in sys.argv:
        clean_artifacts()
    else:
        main()
