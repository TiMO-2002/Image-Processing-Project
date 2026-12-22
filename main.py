"""PyCharm Entry Point — Launches the Unified Image Processing Desktop GUI."""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.gui_app import launch_gui

if __name__ == "__main__":
    launch_gui(smoke_test=("--smoke-test" in sys.argv))
