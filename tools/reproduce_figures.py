"""Rebuild the supplied summaries and figures offline in a separate directory."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "runs" / "figures")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty; choose a new --output path.")
    output.mkdir(parents=True, exist_ok=True)
    source = root / "experiments" / "mnist"
    for pattern in ("*.py", "*.csv"):
        for path in source.glob(pattern):
            shutil.copy2(path, output / path.name)
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str(output / ".matplotlib")
    for name in ("report.py", "scaled.py", "verify_extra.py", "plot.py"):
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, name], cwd=output, env=env, check=True)
    print(f"Rebuilt figures and summaries: {output}")


if __name__ == "__main__":
    main()

