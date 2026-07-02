#!/usr/bin/env python3
"""Setup script: install dependencies and clone YOLOv5 v7.0."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    print("Installing Python dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)

    print("Ensuring YOLOv5 v7.0 repository...")
    from rtod_models.loader import ensure_yolov5_repo
    ensure_yolov5_repo()

    print("Setup complete.")
    print("\nQuick start:")
    print("  python detect.py --source webcam")
    print("  python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
