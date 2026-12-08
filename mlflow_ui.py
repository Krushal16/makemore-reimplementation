"""
Open the MLflow dashboard for this project on any computer.

    python mlflow_ui.py

The tracking database (mlflow.db) was created on another laptop and remembers that laptop's
folder for the saved plots and weights. This script first points those paths at THIS
repository's mlruns/ folder, then starts the MLflow UI at http://127.0.0.1:5000.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from makemore_utils import MLFLOW_DB, _relocate_mlflow_store  # noqa: E402

if __name__ == "__main__":
    _relocate_mlflow_store()
    print("Open http://127.0.0.1:5000 and choose the experiment 'makemore-reimplementation'. Ctrl+C to stop.")
    subprocess.run([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", f"sqlite:///{MLFLOW_DB.as_posix()}"])
