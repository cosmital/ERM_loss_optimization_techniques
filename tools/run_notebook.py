"""Execute the explanatory notebook without downloading MNIST or changing source results."""
from pathlib import Path
import argparse
import os
import tempfile

import nbformat
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=root / "runs" / "calibration_risk_prediction.ipynb"
    )
    args = parser.parse_args()
    source = root / "notebooks" / "calibration_risk_prediction.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    with tempfile.TemporaryDirectory(prefix="erm-notebook-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(cache) / "matplotlib"))
        os.environ.setdefault("IPYTHONDIR", str(Path(cache) / "ipython"))
        NotebookClient(
            notebook,
            timeout=300,
            kernel_name="python3",
            resources={"metadata": {"path": str(root)}},
            allow_errors=False,
        ).execute()
    nbformat.validate(notebook)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)
    print(f"Executed notebook: {output}")


if __name__ == "__main__":
    main()

