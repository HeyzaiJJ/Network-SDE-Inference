#!/usr/bin/env python3
"""
Estimate the maximum Lyapunov exponent from a multivariate fMRI time series.

The CSV is expected to contain either:
  - rows = time points, columns = brain regions, or
  - rows = brain regions, columns = time points, with --transpose.

For your file, the shape is 186 x 100, so use the default orientation:
rows are time points and columns are brain regions.

Method:
  1. Treat each time point as one state vector in R^100.
  2. Z-score each brain region across time.
  3. For each time point, find its nearest neighbor while excluding nearby
     time points using a Theiler window.
  4. Track how the paired distances grow over future lags k.
  5. Fit a line to mean(log(distance(k))) over a chosen lag range.

The fitted slope is the maximum Lyapunov exponent. If TR is in seconds,
the unit is 1/second; if TR is 1, the unit is 1/time-point.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class LyapunovResult:
    mle: float
    intercept: float
    fit_lags: np.ndarray
    fit_times: np.ndarray
    divergence_curve: np.ndarray
    valid_pair_counts: np.ndarray
    data_shape: tuple[int, int]


def load_timeseries(path: str | Path, transpose: bool = False) -> np.ndarray:
    """Load CSV as a 2D array shaped (time_points, regions)."""
    x = np.loadtxt(path, delimiter=",")
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D CSV, got shape {x.shape}")
    if transpose:
        x = x.T
    if not np.all(np.isfinite(x)):
        raise ValueError("The CSV contains NaN or infinite values.")
    return x.astype(float)


def zscore_columns(x: np.ndarray) -> np.ndarray:
    """Z-score each region across time."""
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, ddof=1, keepdims=True)
    std[std == 0] = 1.0
    return (x - mean) / std


def pca_reduce(x: np.ndarray, n_components: int | None) -> np.ndarray:
    """Optional PCA using NumPy SVD. Returns scores with n_components columns."""
    if n_components is None:
        return x
    if n_components <= 0:
        raise ValueError("--pca-components must be positive.")
    max_components = min(x.shape)
    if n_components > max_components:
        raise ValueError(
            f"--pca-components={n_components} exceeds max allowed {max_components}."
        )

    centered = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    return u[:, :n_components] * s[:n_components]


def pairwise_distances(x: np.ndarray) -> np.ndarray:
    """Euclidean pairwise distance matrix for rows of x."""
    diffs = x[:, None, :] - x[None, :, :]
    return np.sqrt(np.sum(diffs * diffs, axis=2))


def nearest_neighbors_with_theiler(
    distances: np.ndarray,
    theiler_window: int,
) -> np.ndarray:
    """
    Find nearest neighbor for each time point, excluding points too close in time.

    theiler_window=2 excludes i itself plus i +/- 1 and i +/- 2.
    """
    if theiler_window < 0:
        raise ValueError("--theiler-window must be non-negative.")

    d = distances.copy()
    n = d.shape[0]
    idx = np.arange(n)
    temporal_gap = np.abs(idx[:, None] - idx[None, :])
    d[temporal_gap <= theiler_window] = np.inf

    nn = np.argmin(d, axis=1)
    if not np.all(np.isfinite(d[idx, nn])):
        raise ValueError(
            "Could not find valid nearest neighbors. Try a smaller Theiler window."
        )
    return nn


def estimate_max_lyapunov(
    x: np.ndarray,
    tr: float = 1.0,
    theiler_window: int = 2,
    max_lag: int | None = None,
    fit_start: int = 1,
    fit_end: int | None = None,
    pca_components: int | None = None,
) -> LyapunovResult:
    """
    Estimate maximum Lyapunov exponent from multivariate states.

    Parameters
    ----------
    x:
        Array shaped (time_points, regions).
    tr:
        Repetition time. Use seconds if you want the exponent in 1/second.
    theiler_window:
        Exclude nearest-neighbor candidates within this many time points.
    max_lag:
        Maximum future lag k used to build the divergence curve.
        Default: min(20, n_time // 5).
    fit_start, fit_end:
        Lags used for the linear fit. The fit uses fit_start <= k <= fit_end.
    pca_components:
        Optional PCA dimensionality before distance calculations.
    """
    if x.ndim != 2:
        raise ValueError("x must be a 2D array shaped (time_points, regions).")
    if tr <= 0:
        raise ValueError("--tr must be positive.")

    n_time, _ = x.shape
    if n_time < 20:
        raise ValueError("Too few time points for a meaningful estimate.")

    if max_lag is None:
        max_lag = min(20, n_time // 5)
    if max_lag < 2:
        raise ValueError("--max-lag must be at least 2.")
    if max_lag >= n_time:
        raise ValueError("--max-lag must be smaller than the number of time points.")

    if fit_end is None:
        fit_end = max_lag // 2
    if not (0 <= fit_start < fit_end <= max_lag):
        raise ValueError("Require 0 <= fit_start < fit_end <= max_lag.")

    x_processed = zscore_columns(x)
    x_processed = pca_reduce(x_processed, pca_components)

    distances = pairwise_distances(x_processed)
    nn = nearest_neighbors_with_theiler(distances, theiler_window)

    divergence = np.full(max_lag + 1, np.nan, dtype=float)
    counts = np.zeros(max_lag + 1, dtype=int)
    eps = np.finfo(float).eps

    for k in range(max_lag + 1):
        logs = []
        for i, j in enumerate(nn):
            if i + k < n_time and j + k < n_time:
                dist = np.linalg.norm(x_processed[i + k] - x_processed[j + k])
                logs.append(np.log(max(dist, eps)))
        if logs:
            divergence[k] = float(np.mean(logs))
            counts[k] = len(logs)

    fit_lags = np.arange(fit_start, fit_end + 1)
    fit_times = fit_lags * tr
    fit_values = divergence[fit_lags]
    valid = np.isfinite(fit_values)
    if valid.sum() < 2:
        raise ValueError("Not enough finite divergence values in the fit range.")

    slope, intercept = np.polyfit(fit_times[valid], fit_values[valid], deg=1)

    return LyapunovResult(
        mle=float(slope),
        intercept=float(intercept),
        fit_lags=fit_lags[valid],
        fit_times=fit_times[valid],
        divergence_curve=divergence,
        valid_pair_counts=counts,
        data_shape=x.shape,
    )


def save_divergence_curve(path: str | Path, result: LyapunovResult, tr: float) -> None:
    """Save lag, time, mean log divergence, and pair counts as CSV."""
    lags = np.arange(result.divergence_curve.size)
    out = np.column_stack(
        [
            lags,
            lags * tr,
            result.divergence_curve,
            result.valid_pair_counts,
        ]
    )
    header = "lag,time,mean_log_distance,valid_pair_count"
    np.savetxt(path, out, delimiter=",", header=header, comments="")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate maximum Lyapunov exponent from multivariate fMRI CSV."
    )
    parser.add_argument("csv_path", help="Input CSV path.")
    parser.add_argument(
        "--transpose",
        action="store_true",
        help="Use this if rows are regions and columns are time points.",
    )
    parser.add_argument(
        "--tr",
        type=float,
        default=1.0,
        help="Repetition time. Default 1.0 gives units per time point.",
    )
    parser.add_argument(
        "--theiler-window",
        type=int,
        default=2,
        help="Exclude nearest neighbors within +/- this many time points.",
    )
    parser.add_argument(
        "--max-lag",
        type=int,
        default=None,
        help="Maximum future lag for divergence curve. Default min(20, n_time//5).",
    )
    parser.add_argument(
        "--fit-start",
        type=int,
        default=1,
        help="First lag included in linear fit.",
    )
    parser.add_argument(
        "--fit-end",
        type=int,
        default=None,
        help="Last lag included in linear fit. Default max_lag//2.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=None,
        help="Optional PCA dimension before nearest-neighbor search, e.g. 10.",
    )
    parser.add_argument(
        "--save-curve",
        type=str,
        default=None,
        help="Optional output CSV for the divergence curve.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    x = load_timeseries(args.csv_path, transpose=args.transpose)
    result = estimate_max_lyapunov(
        x,
        tr=args.tr,
        theiler_window=args.theiler_window,
        max_lag=args.max_lag,
        fit_start=args.fit_start,
        fit_end=args.fit_end,
        pca_components=args.pca_components,
    )

    unit = "1/second" if args.tr != 1.0 else "1/time-point"
    print(f"data shape: {result.data_shape[0]} time points x {result.data_shape[1]} regions")
    print(f"fit lags: {int(result.fit_lags[0])}..{int(result.fit_lags[-1])}")
    print(f"maximum Lyapunov exponent: {result.mle:.8g} {unit}")
    print(f"fit intercept: {result.intercept:.8g}")

    if args.save_curve:
        save_divergence_curve(args.save_curve, result, args.tr)
        print(f"saved divergence curve: {args.save_curve}")


if __name__ == "__main__":
    main()
