"""Entry point — evaluator runs: python run.py"""
import subprocess
import sys
import os

if __name__ == "__main__":
    # Ensure the project root is on PYTHONPATH so all imports resolve correctly
    os.environ.setdefault("PYTHONPATH", os.getcwd())
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.headless", "true"  # Prevents auto-opening browser; works on headless eval machines
    ])
