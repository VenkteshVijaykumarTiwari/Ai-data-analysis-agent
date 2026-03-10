#!/usr/bin/env python3
"""
AI Data Analysis Agent — Quick Start Script
Installs dependencies and launches the FastAPI backend.
"""

import subprocess
import sys
import os
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"

REQUIRED_PACKAGES = [
    "fastapi",
    "uvicorn[standard]",
    "pandas",
    "numpy",
    "scikit-learn",
    "scipy",
    "plotly",
    "openpyxl",
    "python-multipart",
]

def install_packages():
    print("📦 Checking and installing dependencies…")
    for pkg in REQUIRED_PACKAGES:
        pkg_name = pkg.split("[")[0]
        try:
            __import__(pkg_name.replace("-", "_"))
        except ImportError:
            print(f"  Installing {pkg}…")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
    print("✅ All dependencies ready.\n")

def open_browser():
    """Open the frontend after a short delay."""
    time.sleep(2.5)
    index_path = FRONTEND / "index.html"
    # Try to open with default browser
    try:
        webbrowser.open(f"file://{index_path.absolute()}")
        print(f"🌐 Opened frontend: {index_path}")
    except Exception:
        print(f"👉 Open manually: {index_path}")

def main():
    print("=" * 55)
    print("  ⬡  AI Data Analysis Agent")
    print("=" * 55)
    print()

    install_packages()

    print("🚀 Starting FastAPI backend on http://localhost:8000")
    print("🌐 Frontend: Open frontend/index.html in your browser")
    print("   (Or it will open automatically in a moment)")
    print()
    print("Press Ctrl+C to stop.\n")

    import threading
    t = threading.Thread(target=open_browser, daemon=True)
    t.start()

    os.chdir(BACKEND)
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "main:app",
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload",
    ])

if __name__ == "__main__":
    main()
