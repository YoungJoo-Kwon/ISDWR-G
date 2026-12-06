"""Run existing executable assertion tests in isolated model directories."""
from pathlib import Path
import subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
for model, tests in [("isdwr_v26", ["test_lwi.py", "test_improvements.py"]), ("isdwr_v27", ["test_lwi.py", "test_improvements.py", "test_burnout_state.py"])]:
    for test in tests:
        print(f"{model}/{test}", flush=True)
        subprocess.run([sys.executable,test], cwd=ROOT/model, check=True)
print("PASS: selected executable tests")
