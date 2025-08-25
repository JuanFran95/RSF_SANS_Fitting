"""
Minimal, reproducible fitting pipeline for the RSF SANS model set.

- Reads a CSV with columns: q, I(t0), I(t1), ..., I(tN)
- Reads a matching CSV of errors: q, err(t0), err(t1), ..., err(tN)
- Fits the extended model `models.func2` to each time column
- Saves results to ./outputs/<run_id>/<basename>_fit_results.npz

This example is intentionally compact and dependency-light. It is
sufficient to reproduce the analysis logic used in the manuscript.
"""

from __future__ import annotations
import sys
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit
from typing import Tuple, List

from models import func, func2


def fit_timepoint(q: np.ndarray,
                  I: np.ndarray,
                  err: np.ndarray,
                  p0_func: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Two-step fit at one time point:
      1) Fit baseline model `func` to get a stable starting point.
      2) Fit extended model `func2` with moderated bounds based on step 1.

    Returns best-fit parameters and 1σ uncertainties for func2.
    """
    # ---- Step 1: baseline fit ----
    if p0_func is None:
        p0_func = np.array([5e-8, 3.0, 2.0, 100.0, 2.0, 2e-2])  # a, n, c, eta, m, b

    # Use a restricted q window for the initial step if desired (example keeps all points)
    popt1, pcov1 = curve_fit(func, q, I, p0=p0_func, sigma=err, absolute_sigma=True, maxfev=10000)
    perr1 = np.sqrt(np.diag(pcov1))

    # ---- Step 2: extended fit ----
    # Seed func2 based on func
    a, n, c, eta, m, b = popt1
    p0_func2 = np.array([a, n, c, eta, m, 0.25, 0.016, 0.005, b])

    # Bounds: loose, scale-aware; tweak if your datasets need stricter ranges
    lower = p0_func2 * 0.1
    upper = p0_func2 * 10.0

    # Protect key parameters
    lower[:2] = [0.0, 0.0]     # a, n >= 0
    upper[:2] = [np.inf, 5.0]  # n <= 5
    # Gaussian group (d, q0, sigma)
    lower[5:8] = [0.0, 0.015, 0.005]
    upper[5:8] = [2.0, 0.03, 0.015]

    popt2, pcov2 = curve_fit(
        func2, q, I,
        p0=p0_func2, sigma=err, absolute_sigma=True,
        method='trf', bounds=(lower, upper), maxfev=20000
    )
    perr2 = np.sqrt(np.diag(pcov2))
    return popt2, perr2


def run(data_csv: Path, errors_csv: Path, outdir: Path,
        start_col: int | None, end_col: int | None) -> Path:
    data = np.loadtxt(data_csv, delimiter=',', skiprows=1)
    errs = np.loadtxt(errors_csv, delimiter=',', skiprows=1)

    q = data[:, 0]
    I_all = data[:, 1:]
    E_all = errs[:, 1:]

    n_cols = I_all.shape[1]
    s = start_col or 0
    e = end_col if end_col is not None else n_cols
    if not (0 <= s < e <= n_cols):
        raise ValueError(f"Invalid column slice: {s}:{e} for n_cols={n_cols}")

    params = []
    errors = []
    fits = []
    chis = []

    any_success = False
    p0_func = None

    for i in range(s, e):
        I = I_all[:, i]
        E = E_all[:, i]
        try:
            popt, perr = fit_timepoint(q, I, E, p0_func=p0_func)
            any_success = True
            params.append(popt)
            errors.append(perr)
            fits.append(func2(q, *popt))
            chi = np.mean(((I - fits[-1]) / E) ** 2)
            chis.append(chi)
            # Warm-start the next time point from this one's baseline result
            p0_func = np.array([popt[0], popt[1], popt[2], popt[3], popt[4], popt[8]])
            print(f"[{i}] chi2={chi:.3f}")
        except Exception as ex:
            print(f"[{i}] Fit failed: {ex}")
            params.append(np.full(9, np.nan))
            errors.append(np.full(9, np.nan))
            fits.append(np.full_like(q, np.nan))
            chis.append(np.nan)

    run_id = time.strftime("%Y%m%d-%H%M%S")
    outdir = (outdir / run_id).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    out_npz = outdir / f"{data_csv.stem}_fit_results.npz"
    np.savez(out_npz,
             q=q, data=I_all[:, s:e], errors=E_all[:, s:e],
             fits=np.array(fits, dtype=object),
             chi=np.array(chis),
             parameters=np.array(params),
             errors_parameters=np.array(errors))

    print(f"Saved results to: {out_npz}")
    if not any_success:
        # Non-zero exit code is useful in CI to flag total failure
        sys.exit(2)
    return out_npz


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Minimal SANS fitting example for RSF gelation.")
    p.add_argument("--data", required=True, type=Path, help="Path to CSV with q, I(t0..tN)")
    p.add_argument("--errors", required=True, type=Path, help="Path to CSV with q, err(t0..tN)")
    p.add_argument("--outdir", default=Path("./outputs"), type=Path, help="Directory to store outputs")
    p.add_argument("--start-col", type=int, default=None, help="First time column index (0-based, default 0)")
    p.add_argument("--end-col", type=int, default=None, help="End column index (exclusive)")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run(args.data, args.errors, args.outdir, args.start_col, args.end_col)
