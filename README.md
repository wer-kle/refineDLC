# refineDLC
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

**refineDLC** is a modular, command-line toolkit for post‑processing DeepLabCut (DLC) coordinate outputs.
It includes six standalone scripts. Each accepts a single CSV or a directory of CSVs.

- `clean_coordinates.py`
- `likelihood_filter.py`
- `position_filter.py`
- `interpolate.py`
- `plot_trajectories.py`
- `plot_displacements.py`

The toolkit standardizes cleaning, filtering, outlier removal, interpolation, and visualization of trajectories to improve reproducibility and interpretability of DLC-derived kinematic data.

**Key features**

- Single or batch processing for all steps
- Likelihood-based masking via global or **per‑bodypart** criteria (threshold or percentile)
- Positional outlier filtering via fixed thresholds or robust statistics
- Gap filling with linear or spline interpolation (bounded by user-defined maximum gap)
- Publication-ready trajectory and displacement plots
- Optional likelihood summary with percentile cutoffs or percentages of frames masked for each bodypart and file

---

## Installation

1. Ensure **Python 3.10+** is installed.
2. Create and activate a virtual environment (recommended).
3. Clone the repository.
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. (Optional) Install in editable mode:
   ```bash
   pip install -e .
   ```

---

## Requirements

- Python 3.10+
- pandas
- numpy
- scipy
- matplotlib
- statsmodels (for skew-adjusted IQR)

After installing the requirements, run `python -m pytest -q` from the repository root to check the pipeline on synthetic data.

---

## Repository Structure

```
refineDLC/
├── README.md
├── setup.py
├── requirements.txt
├── LICENSE
├── refinedlc/
│   ├── __init__.py
│   ├── clean_coordinates.py
│   ├── likelihood_filter.py
│   ├── position_filter.py
│   ├── interpolate.py
│   ├── plot_trajectories.py
│   └── plot_displacements.py
└── tests/
    ├── test_clean_coordinates.py
    ├── test_likelihood_filter.py
    ├── test_position_filter.py
    ├── test_interpolate.py
    ├── test_plot_trajectories.py
    ├── test_plot_displacements.py
    └── test_pipeline.py
```

---

## Usage

All scripts can be invoked via:

```bash
python -m refinedlc.<script_name> [OPTIONS]
```

or directly:

```bash
python refinedlc/<script_name>.py [OPTIONS]
```

Installing with `python -m pip install -e .` also provides the commands `refinedlc-clean`, `refinedlc-likelihood`, `refinedlc-position`, `refinedlc-interpolate`, `refinedlc-plot-trajectories` and `refinedlc-plot-displacements`.

### Input Modes (mutually exclusive)

- `--input <FILE.csv>` : process a single CSV  
- `--input-dir <DIR>` : process all `*.csv` in the specified directory  

### Output Targets

- For the four processing steps, use `--output <FILE.csv>` with `--input` and `--output-dir <DIR>` with `--input-dir`.
- Both plotting commands write PNGs to `--output-dir` in either mode.
- Use separate directories for raw files and each processing step. Save summaries outside the input directories so they are never processed as tracks.

Frame identifiers are preserved in the `frame` column when present. The filters, gap lengths and plots use the order of rows in the input CSV. They assume a constant time step between adjacent rows and do not reconstruct frames removed during cleaning.

---

## Script Summaries

### 1. clean_coordinates.py

Use a standard single-animal DeepLabCut CSV with three header rows (`scorer`, `bodyparts`, `coords`) or a flat CSV with columns such as `knee1_x`, `knee1_y` and `knee1_likelihood`. The cleaner writes a single header row. For multi-animal exports, separate the individuals before cleaning.

- By default, multiply y coordinates by −1. Use `--no-invert-y` to keep the original values.
- Remove frames only when all x and y coordinates are zero within a tolerance of 1e-9. Missing values do not count as zeros.
- Exclude landmarks by exact name after checking for zero frames. For example, excluding `leg` leaves `leg_tip` intact.

**Core options:**
- `--input/--input-dir`
- `--output/--output-dir`
- `--exclude "bp1,bp2,..."`
- `--no-invert-y`

---

### 2. likelihood_filter.py

Mask the x and y coordinates only when the likelihood falls below the cutoff. Keep all original likelihood scores.

- **Global threshold**  
  `--threshold <VAL>` (0.0–1.0)  
  → Use the same likelihood cutoff for all bodyparts.

- **Global percentile**  
  `--percentile <N>` (0–100)  
  → Compute the Nth percentile of each bodypart’s likelihoods separately for each file.

- **Per-bodypart thresholds (override global)**  
  `--threshold-per BODYPART=VAL` (repeatable)  
  → Apply a specific fixed threshold for selected bodyparts, e.g. `--threshold-per knee1=0.85`.

- **Per-bodypart percentiles (override global)**  
  `--percentile-per BODYPART=N` (repeatable)  
  → Apply a specific percentile-based cutoff for selected bodyparts, e.g. `--percentile-per withers=10`.

- **Summary reporting (optional)**  
  `--summary-csv <FILE>`  
  → Writes a wide-format CSV summarizing the *applied* criteria per bodypart and file.  
  • With `--percentile`/`--percentile-per`: records the **computed threshold value** (per bodypart).  
  • With `--threshold`/`--threshold-per`: records the **percentage of frames below the threshold** (per bodypart).

**Notes & precedence:**

- Use the exact name before `_likelihood` in the CSV header. For example, `knee1_likelihood` corresponds to `knee1`.
- If a named bodypart is missing from a file, the script logs a warning and skips that bodypart for that file.
- Each per-bodypart setting overrides either global option. Without a global option, only named bodyparts are filtered and included in the summary.
- If both per-bodypart options target the same name, `--threshold-per` takes precedence and the script logs a warning.

**Core options:**
- `--input/--input-dir`
- `--output/--output-dir`
- `--threshold <0.0–1.0>` | `--percentile <0–100>`
- `--threshold-per BODYPART=VAL` (repeatable)
- `--percentile-per BODYPART=N` (repeatable)
- `--summary-csv <FILE>`

---

### 3. position_filter.py

Calculate displacement between adjacent rows for each bodypart using `--method euclidean` (default), `x` or `y`. Mask both coordinates of the later row when the displacement is flagged. The first row has no incoming displacement and is excluded from the cutoff calculation.

Choose one filtering rule.

- `--threshold <PX>` masks values above a fixed displacement in pixels.
- `--stat-method mad|iqr|adj_iqr|std` flags outliers on either side of the distribution using modified z-scores, IQR fences, skew-adjusted IQR fences or standard z-scores. The optional `--log-transform` applies the rule to log(displacement + 1e-8).
- `--percentile <N>` masks displacements above the Nth percentile for each bodypart.

---

### 4. interpolate.py

Fill a gap only if it has an observation on **both sides** and its entire length is at most `--max-gap` rows. Longer gaps and gaps at the beginning or end remain empty. Each coordinate is handled separately. Likelihood values are preserved.

- `--max-gap <INT>` defaults to 5. Use 0 to disable filling. The original spelling `--max_gap` also works.
- `--method linear|zero|slinear|cubic|spline` defaults to linear. Cubic and spline interpolation fall back to linear if fewer than four observations are available.
- `--bodyparts left_knee poll` limits interpolation to named landmarks. Comma-separated lists also work.
- `--displacement-threshold <PX>` rejects newly interpolated coordinates adjacent to a jump above the limit and preserves measurements from the input.

---

### 5. plot_trajectories.py

Generate displacement-over-time plots and/or 2D XY trajectory plots for specified bodyparts from DLC outputs with single-row headers (`<bodypart>_x`, `<bodypart>_y`, `<bodypart>_likelihood`).

**Core options:**
- `--input/--input-dir`
- `--bodyparts "bp1,bp2,..."` or `--bodyparts all`
- `--output-dir <DIR>` (required)
- `--color <str>` (default: `"blue"`)
- `--plot-displacement`
- `--plot-trajectory`  
  *(if neither flag is provided, both are generated)*

---

### 6. plot_displacements.py

Overlay frame-to-frame displacements for several landmarks. Specify `--bodyparts "bp1,bp2,..."` and `--output-dir <DIR>`. Use `--per-bodypart` for separate plots.

- `--min-likelihood <VAL>` masks low-confidence coordinates before calculating differences when likelihood scores are present.
- `--moving-average <N>` places each complete trailing window at its final frame. Smoothing resumes once the window no longer contains a missing value.
- `--cumulative` adds the running sum of the original step lengths in pixels on a second axis. Missing steps leave breaks in the curve and contribute no distance.

---

## Examples

### Full pipeline on single files

```bash
python refinedlc/clean_coordinates.py --input raw.csv --output cleaned.csv --exclude "nose,tail"
python refinedlc/likelihood_filter.py --input cleaned.csv --output lik.csv --threshold 0.6 --summary-csv lik_summary.csv
python refinedlc/position_filter.py --input lik.csv --output pos.csv --method euclidean --threshold 30
python refinedlc/interpolate.py --input pos.csv --output interp.csv --method cubic --max-gap 5
```

### Batch pipeline

```bash
python refinedlc/clean_coordinates.py --input-dir raw_csvs/ --output-dir cleaned_csvs/ --exclude "elbow,knee"
python refinedlc/likelihood_filter.py --input-dir cleaned_csvs/ --output-dir lik_csvs/ --threshold 0.6 --summary-csv lik_summary.csv
python refinedlc/position_filter.py --input-dir lik_csvs/ --output-dir pos_csvs/ --method euclidean --stat-method mad
python refinedlc/interpolate.py --input-dir pos_csvs/ --output-dir interp_csvs/ --method linear --max-gap 3
```

### Percentile-based filtering

```bash
python refinedlc/likelihood_filter.py --input cleaned.csv --output filtered.csv --percentile 10 --summary-csv lik_summary.csv
```

### Per-bodypart thresholds

```bash
python refinedlc/likelihood_filter.py --input cleaned.csv --output filtered.csv --threshold-per knee1=0.85 --threshold-per nostril=0.60 --summary-csv lik_summary.csv
```

### Per-bodypart percentiles (with global default)

```bash
python refinedlc/likelihood_filter.py --input-dir cleaned_csvs/ --output-dir filtered_csvs/ --percentile 5 --percentile-per withers=10 --percentile-per poll=2 --summary-csv lik_summary.csv
```

### Combining per-bodypart rules

Use a fixed cutoff of 0.85 for `knee1`, the 10th percentile for `withers` and a fixed cutoff of 0.60 for all other bodyparts.

```bash
python refinedlc/likelihood_filter.py --input cleaned.csv --output filtered.csv \
  --threshold 0.60 --threshold-per knee1=0.85 --percentile-per withers=10
```

### Trajectory plotting

```bash
# Single file, both displacement and trajectory
python refinedlc/plot_trajectories.py --input interp.csv --bodyparts withers,stifle --output-dir plots/

# Batch mode, displacement only, custom color
python refinedlc/plot_trajectories.py --input-dir interp_csvs/ --bodyparts withers,stifle --plot-displacement --color magenta --output-dir plots/
```

---

### Displacement overlay

```bash
python refinedlc/plot_displacements.py --input interp.csv --bodyparts withers,stifle --moving-average 5 --cumulative --output-dir plots/
```

---

## Citation

Weronika Klecel, Hadley Rahael, Samantha A. Brooks (2025).  
*refineDLC: an advanced post-processing pipeline for DeepLabCut outputs*.  
bioRxiv. https://doi.org/10.1101/2025.04.09.648046

---

## Data Availability

The datasets used for validation of the presented software are available on Zenodo: https://doi.org/10.5281/zenodo.15186150

---


