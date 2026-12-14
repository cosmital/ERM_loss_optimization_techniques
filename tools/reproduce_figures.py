"""Rebuild the supplied summaries and figures offline in a separate directory."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "runs" / "figures")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--legacy",
        action="store_true",
        help="Rebuild the historical restricted-direction study",
    )
    mode.add_argument(
        "--input",
        type=Path,
        default=root / "experiments/calibration/results",
        help="Directory with splits.csv and full_cv.csv",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty; choose a new --output path.")
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str(output / ".matplotlib")
    env["MPLBACKEND"] = "Agg"
    if not args.legacy:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.calibration.report",
                str(args.input.resolve()),
                str(output),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        print(f"Rebuilt figures and summaries in {output}")
        return
    source = root / "experiments" / "mnist"
    for pattern in ("*.py", "*.csv"):
        for path in source.glob(pattern):
            shutil.copy2(path, output / path.name)
    for name in ("report.py", "scaled.py", "verify_extra.py", "plot.py"):
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, name], cwd=output, env=env, check=True)
    print(f"Rebuilt figures and summaries: {output}")


if __name__ == "__main__":
    main()
