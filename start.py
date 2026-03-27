"""Alternative entry point — evaluator may run python start.py instead of python run.py"""
import subprocess
import sys
import os

if __name__ == "__main__":
    # Same as run.py — both entry points must work identically
    os.environ.setdefault("PYTHONPATH", os.getcwd())
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.headless", "true"
    ])
