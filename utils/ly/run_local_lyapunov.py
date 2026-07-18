#!/usr/bin/env python3
"""
Batch local runner for estimating maximum Lyapunov exponents from fMRI CSV files.

How to use:
  1. Change the settings in the CONFIG section if needed.
  2. Run:
       python3 run_local_lyapunov.py

The script scans one folder for CSV files, computes one result per file, and
saves all results into a single CSV.

This script expects compute_fmri_max_lyapunov.py to be in the same folder.
"""

from __future__ import annotations

import csv
from pathlib import Path

from compute_fmri_max_lyapunov import (
    estimate_max_lyapunov,
    load_timeseries,
    save_divergence_curve,
)


# =========================
# CONFIG: edit these values
# =========================

# Folder containing your fMRI CSV files.
# Put all subject CSV files into the "data" folder next to this script, or
# replace this path with your own local data folder.
DATA_FOLDER = Path(__file__).with_name("Anomic")

# File pattern to process. Use "*.csv" for all CSV files in DATA_FOLDER.
FILE_PATTERN = "*.csv"

# If True, also process CSV files in subfolders of DATA_FOLDER.
RECURSIVE = False

# Your CSV is currently 186 rows x 100 columns, i.e. rows=time points,
# columns=brain regions. Keep TRANSPOSE=False for this format.
TRANSPOSE = False

# If you know the fMRI repetition time, set it here, e.g. TR = 2.0.
# If TR = 1.0, the exponent unit is 1/time-point.
TR = 1.0

# Exclude temporally nearby points when finding nearest neighbors.
THEILER_WINDOW = 2

# Maximum future lag used to build the divergence curve.
# None means min(20, number_of_time_points // 5).
MAX_LAG = None

# Linear fit range over the divergence curve.
FIT_START = 1
FIT_END = 10

# Optional PCA before nearest-neighbor search.
# Use None for the full 100-dimensional signal, or try 10 for a stabler estimate.
PCA_COMPONENTS = None

# Output summary CSV containing all files.
OUTPUT_RESULTS = Path(__file__).with_name("Anomic_lyapunov_results.csv")

# Optional: save one divergence-curve CSV per input file.
SAVE_EACH_DIVERGENCE_CURVE = False
DIVERGENCE_CURVE_FOLDER = Path(__file__).with_name("divergence_curves")


def find_csv_files(folder: Path) -> list[Path]:
    """Return sorted CSV paths from the configured folder."""
    if not folder.exists():
        raise FileNotFoundError(f"DATA_FOLDER not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"DATA_FOLDER is not a folder: {folder}")

    paths = folder.rglob(FILE_PATTERN) if RECURSIVE else folder.glob(FILE_PATTERN)
    return sorted(path for path in paths if path.is_file())


def make_success_row(csv_path: Path, result) -> dict[str, object]:
    """Build one successful summary row for the output CSV."""
    return {
        "file_name": csv_path.name,
        "file_path": str(csv_path),
        "status": "ok",
        "error": "",
        "n_time_points": result.data_shape[0],
        "n_regions": result.data_shape[1],
        "maximum_lyapunov_exponent": result.mle,
        "unit": "1/second" if TR != 1.0 else "1/time-point",
        "fit_intercept": result.intercept,
        "fit_lag_start": int(result.fit_lags[0]),
        "fit_lag_end": int(result.fit_lags[-1]),
        "tr": TR,
        "theiler_window": THEILER_WINDOW,
        "max_lag_used": int(result.divergence_curve.size - 1),
        "pca_components": "" if PCA_COMPONENTS is None else PCA_COMPONENTS,
        "transpose": TRANSPOSE,
    }


def make_error_row(csv_path: Path, error: Exception) -> dict[str, object]:
    """Build one failed summary row for the output CSV."""
    return {
        "file_name": csv_path.name,
        "file_path": str(csv_path),
        "status": "error",
        "error": str(error),
        "n_time_points": "",
        "n_regions": "",
        "maximum_lyapunov_exponent": "",
        "unit": "1/second" if TR != 1.0 else "1/time-point",
        "fit_intercept": "",
        "fit_lag_start": FIT_START,
        "fit_lag_end": "" if FIT_END is None else FIT_END,
        "tr": TR,
        "theiler_window": THEILER_WINDOW,
        "max_lag_used": "" if MAX_LAG is None else MAX_LAG,
        "pca_components": "" if PCA_COMPONENTS is None else PCA_COMPONENTS,
        "transpose": TRANSPOSE,
    }


def process_one_file(csv_path: Path) -> dict[str, object]:
    """Compute the maximum Lyapunov exponent for one CSV file."""
    x = load_timeseries(csv_path, transpose=TRANSPOSE)
    result = estimate_max_lyapunov(
        x,
        tr=TR,
        theiler_window=THEILER_WINDOW,
        max_lag=MAX_LAG,
        fit_start=FIT_START,
        fit_end=FIT_END,
        pca_components=PCA_COMPONENTS,
    )

    if SAVE_EACH_DIVERGENCE_CURVE:
        DIVERGENCE_CURVE_FOLDER.mkdir(parents=True, exist_ok=True)
        curve_path = DIVERGENCE_CURVE_FOLDER / f"{csv_path.stem}_divergence_curve.csv"
        save_divergence_curve(curve_path, result, TR)

    return make_success_row(csv_path, result)


def save_summary(rows: list[dict[str, object]], output_path: Path) -> None:
    """Save all result rows into one CSV file."""
    if not rows:
        raise ValueError("No rows to save.")

    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    csv_files = find_csv_files(DATA_FOLDER)
    if not csv_files:
        raise FileNotFoundError(f"No files matching {FILE_PATTERN!r} in {DATA_FOLDER}")

    print(f"Found {len(csv_files)} CSV file(s) in: {DATA_FOLDER}")
    rows = []

    for index, csv_path in enumerate(csv_files, start=1):
        print(f"[{index}/{len(csv_files)}] Processing: {csv_path.name}")
        try:
            row = process_one_file(csv_path)
            print(
                "  OK: "
                f"MLE={float(row['maximum_lyapunov_exponent']):.8g} {row['unit']}"
            )
        except Exception as exc:
            row = make_error_row(csv_path, exc)
            print(f"  ERROR: {exc}")
        rows.append(row)

    save_summary(rows, OUTPUT_RESULTS)

    ok_count = sum(row["status"] == "ok" for row in rows)
    error_count = len(rows) - ok_count
    print("--------------------------------")
    print(f"Finished. OK: {ok_count}, errors: {error_count}")
    print(f"Summary saved to: {OUTPUT_RESULTS}")


if __name__ == "__main__":
    main()
