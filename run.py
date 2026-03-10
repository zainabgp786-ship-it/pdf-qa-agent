#!/usr/bin/env python3
# ============================================================
#  run.py — Entry Point
#  Run this file to launch the Streamlit app:
#
#      streamlit run run.py
#
# ============================================================

import subprocess
import sys
import os

if __name__ == "__main__":
    # Get the path to main.py inside the app folder
    app_path = os.path.join(os.path.dirname(__file__), "app", "main.py")

    # Launch Streamlit
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", app_path],
        check=True,
    )
