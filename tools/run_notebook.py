"""Execute the explanatory notebook without downloading MNIST or changing source results."""

import argparse
import os
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def execute_in_process(notebook):
    """Execute this notebook in order on hosts without Jupyter kernel sockets."""
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from traitlets.config import Config

    config = Config()
    config.HistoryManager.enabled = False
    shell = InteractiveShell.instance(config=config)
    count = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        cell.execution_count = count
        cell.outputs = []
        cell.metadata.pop("execution", None)
        with capture_output() as captured:
            result = shell.run_cell(cell.source)
        result.raise_error()
        for output in captured.outputs:
            cell.outputs.append(
                nbformat.v4.new_output(
                    "display_data", data=output.data, metadata=output.metadata
                )
            )
        for name in ("stdout", "stderr"):
            stream = getattr(captured, name)
            if stream:
                cell.outputs.append(
                    nbformat.v4.new_output("stream", name=name, text=stream)
                )


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "runs" / "calibration_risk_prediction.ipynb",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Execute offline using IPython without kernel sockets",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    source = root / "notebooks" / "calibration_risk_prediction.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    with tempfile.TemporaryDirectory(prefix="erm-notebook-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(cache) / "matplotlib"))
        os.environ.setdefault("IPYTHONDIR", str(Path(cache) / "ipython"))
        if args.in_process:
            os.chdir(root)
            execute_in_process(notebook)
        else:
            NotebookClient(
                notebook,
                timeout=300,
                kernel_name="python3",
                resources={"metadata": {"path": str(root)}},
                allow_errors=False,
            ).execute()
    nbformat.validate(notebook)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)
    print(f"Executed notebook: {output}")


if __name__ == "__main__":
    main()
