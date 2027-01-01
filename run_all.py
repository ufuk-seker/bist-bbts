"""
One-command runner for the full BIST100 BBTS quantitative pipeline (Stages 1-4 + Chart).
Usage:
    F:\python\WPy64-3980\python-3.9.8.amd64\python.exe run_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ROOT / "src" / "data_loader.py",
    ROOT / "src" / "evaluate_features.py",
    ROOT / "src" / "bbts_model.py",
    ROOT / "src" / "hmm_regime_test.py",
    ROOT / "src" / "plot_report.py",
]

for script in SCRIPTS:
    print(f"\n{'='*72}\nRunning {script.name}\n{'='*72}")
    res = subprocess.run([sys.executable, str(script)], check=True)
print("\nPipeline complete. See results/ and pine/bist100_bbts.pine.")
