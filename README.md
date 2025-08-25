# RSF SANS Fitting

Minimal, anonymised code to reproduce the analysis logic used for fitting time-resolved SANS measurements of regenerated silk fibroin (RSF) gelation.

## What is included
- `models.py` — model functions:
  - `func`: power-law + Lorentzian + background
  - `func2`: exp-modulated power-law + Lorentzian + Gaussian + background
- `fit_example.py` — a compact two-step fitter that:
  1. Fits `func` (baseline) to seed parameters
  2. Fits `func2` with moderated bounds
  3. Saves parameters, uncertainties, fits, and χ² into a single `.npz`
- `requirements.txt` — Python dependencies

## Quick start
```bash
# 1) Create a virtual environment (optional)
python -m venv .venv && . .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run a test fit with your file naming convention

# Each dataset comes as a pair:
#   data_<sample>.csv
#   error_<sample>.csv
#
# Example:
python fit_example.py \
  --data path/to/data_1_5mgml1_D2O_1GDL_timelapse.csv \
  --errors path/to/error_1_5mgml1_D2O_1GDL_timelapse.csv \
  --outdir ./outputs
```

**CSV format expected**
- `data_<sample>.csv`  : columns = `q, I(t0), I(t1), ...`
- `error_<sample>.csv`: columns = `q, err(t0), err(t1), ...`
Both must share the same `q` vector.

**Outputs**
- Results saved to `./outputs/<run_id>/<data_stem>_fit_results.npz`
  - Arrays: `q`, `data`, `errors`, `fits`, `chi`, `parameters`, `errors_parameters`

## Notes
- Bounds in `fit_example.py` are intentionally moderate and mirror those used in the manuscript.
- The Gaussian triplet `(d, q0, sigma)` is bounded to a narrow range appropriate for an intermediate correlation/peak.
- The example keeps plotting out for simplicity; users can post-process fits to make figures.

## Reproducibility
This code is sufficient to replicate the **analysis** used to derive quantitative parameters. Plotting aesthetics (fonts, layout) are intentionally excluded.

## License
MIT.

