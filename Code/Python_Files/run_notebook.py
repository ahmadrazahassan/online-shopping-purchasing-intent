"""Run the main notebook from the command line (used by Run_Project.bat).

    python Code/Python_Files/run_notebook.py --mode quick   # reuse saved tuned settings (about 3 to 4 min)
    python Code/Python_Files/run_notebook.py --mode full    # also repeat the hyperparameter search (about 7 min)

Every figure and table in Results/ is regenerated. The executed copy of the notebook is
saved as Results/ML_Project_<mode>_run.ipynb, so Code/ML_Project.ipynb itself is never changed.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient

warnings.filterwarnings("ignore", category=RuntimeWarning)   # harmless zmq event-loop notice on Windows

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
NOTEBOOK = CODE_DIR / "ML_Project.ipynb"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Online Shopper ML notebook end to end.")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    args = parser.parse_args()

    nb = nbformat.read(NOTEBOOK, as_version=4)
    if args.mode == "quick":
        for cell in nb.cells:
            if cell.cell_type == "code" and "RUN_SEARCH = True" in cell.source:
                cell.source = cell.source.replace("RUN_SEARCH = True", "RUN_SEARCH = False")

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    total = len(code_cells)
    done = {"n": 0}
    start = time.time()

    def progress(cell, cell_index, execute_reply):   # called by nbclient after each cell
        if cell.cell_type == "code":
            done["n"] += 1
            print(f"  cell {done['n']:>2}/{total} done   ({time.time() - start:5.0f} s)", flush=True)

    print(f"Running {NOTEBOOK.name} in {args.mode} mode ({total} code cells)...", flush=True)
    client = NotebookClient(nb, timeout=3600, kernel_name="python3",
                            resources={"metadata": {"path": str(CODE_DIR)}},
                            on_cell_executed=progress)
    client.execute()

    out = ROOT / "Results" / f"ML_Project_{args.mode}_run.ipynb"
    nbformat.write(nb, out)
    print(f"\nFinished in {time.time() - start:.0f} s. Executed notebook saved to {out.relative_to(ROOT)}")

    results = pd.read_csv(ROOT / "Results" / "tables" / "test_results_tuned_threshold.csv", index_col=0)
    print("\nTest set results (threshold chosen on training data):")
    print(results[["Precision", "Recall", "F1", "MCC", "ROC-AUC", "PR-AUC"]].round(3).to_string())


if __name__ == "__main__":
    main()
