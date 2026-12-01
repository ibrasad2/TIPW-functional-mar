"""Fetch the verified Sugar Process archive and regenerate the experiment outputs."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = (
    "real_data/fetch_sugar.py",
    "simulation.py",
    "coverage_experiment.py",
    "real_data/real_data_analysis.py",
    "real_data/sensitivity_analysis.py",
    "real_data/weight_diagnostics_and_curves.py",
)


def main():
    env = os.environ | {
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "MPLBACKEND": "Agg", "SOURCE_DATE_EPOCH": "1796083200",
    }
    for script in SCRIPTS:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, script], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
