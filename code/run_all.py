"""Run every analysis script in order and compare the results with the manuscript."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["01_descriptives.py", "02_correlations.py", "03_involvement.py", "04_profiles.py",
           "05_validation_composition_ml.py", "check_against_manuscript.py"]

for s in SCRIPTS:
    print(f"== {s}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE, stdout=subprocess.DEVNULL)
    if r.returncode:
        sys.exit(f"{s} failed (exit {r.returncode})")
print("All scripts finished; see outputs/manuscript_check.md")
