"""Execute the notebook with this Python environment in an isolated kernel."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

NOTEBOOK_TIMEOUT_SECONDS = 1800


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    path = root / "영화추천분석.ipynb"
    notebook = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory(prefix="movielens-kernel-") as temporary:
        directory = Path(temporary) / "python3"
        directory.mkdir()
        spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Python 3", "language": "python"}
        (directory / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
        manager = KernelManager(kernel_name="python3", kernel_spec_manager=KernelSpecManager(kernel_dirs=[temporary]))
        client = NotebookClient(notebook, km=manager, timeout=NOTEBOOK_TIMEOUT_SECONDS,
                                resources={"metadata": {"path": str(root)}})
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
    nbformat.write(notebook, path)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if any(cell.execution_count is None for cell in code_cells):
        raise AssertionError("Not every notebook code cell was executed.")
    for cell in code_cells:
        if any(output.output_type == "error" for output in cell.outputs):
            raise AssertionError("Notebook contains an error output.")
    (root / "results/notebook_verification.json").write_text(json.dumps({"executed_code_cells": len(code_cells),
        "error_outputs": 0, "execution_mode": "notebook_cells_executed",
        "scope": "See the notebook REBUILD setting and cell output for actual execution scope."}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
