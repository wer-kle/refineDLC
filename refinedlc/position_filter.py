#!/usr/bin/env python3
"""
position_filter.py

Filters DeepLabCut CSV outputs by removing non-organic outliers in positional changes
between consecutive frames. Supports:
  - Fixed-threshold filtering
  - Robust statistical outlier detection via modified Z-score (MAD), IQR fences (with
    optional skew adjustment), or standard Z-score (mean ± k·SD)
  - Percentile-based trimming
  - Optional log-transformation of the positional changes before outlier detection

Key features:
  - Single-file or batch-directory processing
  - Choice of difference metric: euclidean (default), x-axis, or y-axis changes
  - Fixed threshold mode (--threshold)
  - Robust mode (--stat-method = mad|iqr|adj_iqr|std)
  - Percentile trimming mode (--percentile)
  - Optional log-transform of diffs before robust detection (--log-transform)

Usage examples:
  # 1) Fixed threshold (simple):
  python position_filter.py \
      --input-dir dlc_csvs/ --output-dir cleaned_csvs/ \
      --method euclidean --threshold 30

  # 2) Robust MAD in batch, with log-transform:
  python position_filter.py \
      --input-dir dlc_csvs/ --output-dir cleaned_csvs/ \
      --method euclidean --stat-method mad --mad-threshold 3.5 \
      --log-transform

  # 3) Single file with classical IQR fences:
  python position_filter.py \
      --input in.csv --output out.csv \
      --method x --stat-method iqr --iqr-multiplier 2.0

  # 4) Single file with skew-adjusted IQR (Hubert & Vandervieren) on raw diffs:
  python position_filter.py \
      --input coords.csv --output coords_cleaned.csv \
      --method y --stat-method adj_iqr --iqr-multiplier 1.5

  # 5) Percentile trimming (manually remove > 99th percentile):
  python position_filter.py \
      --input file.csv --output out.csv \
      --method euclidean --percentile 99.0

  # 6) Robust std Z-score, without log-transform:
  python position_filter.py \
      --input file.csv --output out.csv \
      --method y --stat-method std --std-threshold 3.0
"""

import argparse
import logging
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd


def _validate_cutoff(mode, threshold, mad_threshold, iqr_multiplier, std_threshold, percentile):
    cutoffs = {
        'threshold': threshold, 'mad': mad_threshold, 'iqr': iqr_multiplier,
        'adj_iqr': iqr_multiplier, 'std': std_threshold, 'percentile': percentile,
    }
    if mode not in cutoffs:
        raise ValueError(f"Unknown filter mode '{mode}'")
    value = cutoffs[mode]
    if value is None or not np.isfinite(value) or value < 0:
        raise ValueError(f"{mode} requires a finite, non-negative cutoff")
    if mode == 'percentile' and value > 100:
        raise ValueError("Percentile must be between 0 and 100")


def detect_outliers(diff_full: np.ndarray,
                    stat_method: str = 'mad',
                    mad_threshold: float = 3.5,
                    iqr_multiplier: float = 1.5,
                    std_threshold: float = 3.0,
                    percentile: float = None,
                    skew_adjust: bool = False) -> np.ndarray:
    """
    Return boolean mask for outliers in diff_full array (length = n_frames).
    Missing displacements, including the first frame, are represented by NaN.
    Modes:
      - 'mad': modified Z-score > mad_threshold
      - 'iqr': classical IQR fences: [Q1 - m*IQR, Q3 + m*IQR]
      - 'adj_iqr': skew-adjusted IQR (Hubert & Vandervieren) using medcouple
      - 'std': Z-score > std_threshold based on mean and standard deviation
      - 'percentile': remove any value > percentile-th percentile
    """
    # Only consider non-NaN values when computing medians, quartiles, etc.
    diff_valid = diff_full[~np.isnan(diff_full)]
    # No distribution-based rule can distinguish a lone displacement.
    if diff_valid.size < 2:
        return np.zeros(diff_full.shape, dtype=bool)

    if stat_method == 'mad':
        med = np.median(diff_valid)
        mad = np.median(np.abs(diff_valid - med))
        mad = mad if mad != 0.0 else np.finfo(float).eps

        # Convert MAD-based Z-cutoff back to raw thresholds for logging
        upper_cut = med + (mad_threshold * mad / 0.6745)
        lower_cut = med - (mad_threshold * mad / 0.6745)
        logging.info(f"MAD-based thresholds for displacements: lower={lower_cut:.6f}, upper={upper_cut:.6f}")

        mod_z = 0.6745 * (diff_full - med) / mad
        return np.abs(mod_z) > mad_threshold

    elif stat_method == 'iqr':
        q1, q3 = np.nanpercentile(diff_full, [25, 75])
        iqr = q3 - q1

        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        logging.info(f"IQR-based thresholds for displacements: lower={lower:.6f}, upper={upper:.6f} (multiplier={iqr_multiplier})")

        return (diff_full < lower) | (diff_full > upper)

    elif stat_method == 'adj_iqr':
        from statsmodels.stats.stattools import medcouple

        q1, q3 = np.nanpercentile(diff_full, [25, 75])
        iqr = q3 - q1

        MC = medcouple(diff_valid)
        if MC >= 0:
            factor_lower = np.exp(-4 * MC)
            factor_upper = np.exp(3 * MC)
        else:
            factor_lower = np.exp(-3 * MC)
            factor_upper = np.exp(4 * MC)

        lower = q1 - iqr_multiplier * factor_lower * iqr
        upper = q3 + iqr_multiplier * factor_upper * iqr
        logging.info(f"Skew-adjusted IQR thresholds for displacements: lower={lower:.6f}, upper={upper:.6f} (multiplier={iqr_multiplier}, MC={MC:.6f})")

        return (diff_full < lower) | (diff_full > upper)

    elif stat_method == 'std':
        mean = np.nanmean(diff_full)
        std = np.nanstd(diff_full)
        std = std if std != 0.0 else np.finfo(float).eps

        lower = mean - std_threshold * std
        upper = mean + std_threshold * std
        logging.info(f"STD-based thresholds for displacements: lower={lower:.6f}, upper={upper:.6f} (std_threshold={std_threshold})")

        z_scores = (diff_full - mean) / std
        return np.abs(z_scores) > std_threshold

    elif stat_method == 'percentile':
        cut = np.nanpercentile(diff_full, percentile)
        logging.info(f"Percentile-based threshold: cutoff at {percentile}th percentile = {cut:.6f}")
        return diff_full > cut

    else:
        raise ValueError(f"Unknown stat_method '{stat_method}'")


def position_filter(infile: str,
                    outfile: str,
                    method: str = 'euclidean',
                    mode: str | float = 'threshold',
                    threshold: float = None,
                    mad_threshold: float = 3.5,
                    iqr_multiplier: float = 1.5,
                    std_threshold: float = 3.0,
                    percentile: float = None,
                    log_transform: bool = False):
    """
    Load CSV, detect outliers in positional jumps per bodypart,
    and set those X/Y pairs to NaN. Save cleaned CSV.

    mode: 'threshold', 'mad', 'iqr', 'adj_iqr', 'std', or 'percentile'
    threshold: float for fixed threshold mode
    mad_threshold: float for MAD-based robust mode
    iqr_multiplier: float for IQR/adj_IQR-based robust mode
    std_threshold: float for standard-deviation robust mode
    percentile: float between 0 and 100 for percentile trimming
    log_transform: whether to apply log(diffs + δ) before robust detection
    """
    # Earlier versions took a numeric threshold as the fourth positional argument.
    if isinstance(mode, Real):
        if threshold is not None:
            raise ValueError("Threshold specified twice")
        threshold, mode = mode, 'threshold'
    _validate_cutoff(mode, threshold, mad_threshold, iqr_multiplier, std_threshold, percentile)
    logging.info(f"Loading data: {infile}")
    df = pd.read_csv(infile, dtype={'frame': str})
    # Identify all tracked parts (columns ending with '_x' and '_y')
    parts = {col.rsplit('_', 1)[0] for col in df.columns if col.endswith('_x')}

    for part in sorted(parts):
        xcol, ycol = f"{part}_x", f"{part}_y"
        if xcol not in df.columns or ycol not in df.columns:
            continue

        logging.info(f"  Processing '{part}' | method={method}, mode={mode}, log_transform={log_transform}")
        x = df[xcol].to_numpy(dtype=float)
        y = df[ycol].to_numpy(dtype=float)

        # There is no displacement into the first frame. A synthetic zero
        # would distort the fitted cutoffs and can flag the first observation.
        if method == 'euclidean':
            raw_diffs = np.hypot(np.diff(x, prepend=np.nan), np.diff(y, prepend=np.nan))
        elif method == 'x':
            raw_diffs = np.abs(np.diff(x, prepend=np.nan))
        elif method == 'y':
            raw_diffs = np.abs(np.diff(y, prepend=np.nan))
        else:
            raise ValueError(f"Invalid method '{method}'")

        # For fixed-threshold mode: compare raw_diffs > threshold
        if mode == 'threshold':
            mask = raw_diffs > threshold

        else:
            # Robust or percentile mode. Optionally log-transform first.
            if log_transform:
                # Shift by a small delta to avoid log(0)
                delta = 1e-8
                diffs = np.log(raw_diffs + delta)
            else:
                diffs = raw_diffs

            mask = detect_outliers(
                diff_full=diffs,
                stat_method=mode,
                mad_threshold=mad_threshold,
                iqr_multiplier=iqr_multiplier,
                std_threshold=std_threshold,
                percentile=percentile
            )

        # Set flagged X/Y pairs to NaN
        removed_count = int(mask.sum())
        if removed_count:
            df.loc[mask, [xcol, ycol]] = np.nan
        logging.info(f"    Removed {removed_count} outlier frames for '{part}'")

    # Ensure output directory exists
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving cleaned data to {outfile}")
    df.to_csv(outfile, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Filter DLC data by positional change (fixed or robust methods)"
    )
    group_inputs = parser.add_mutually_exclusive_group(required=True)
    group_inputs.add_argument('--input', help="Single input CSV file")
    group_inputs.add_argument('--input-dir', help="Directory of CSV files to filter")

    parser.add_argument('--output', help="Single output CSV file path")
    parser.add_argument('--output-dir', help="Directory to save batch output CSVs")

    parser.add_argument(
        '--method', choices=['euclidean', 'x', 'y'], default='euclidean',
        help="Difference metric: euclidean (default), x, or y"
    )

    # Outlier detection mode: threshold vs. robust vs. percentile
    group_detection = parser.add_mutually_exclusive_group(required=True)
    group_detection.add_argument(
        '--threshold', type=float,
        help="Fixed threshold for positional change (raw units)"
    )
    group_detection.add_argument(
        '--stat-method', choices=['mad', 'iqr', 'adj_iqr', 'std'],
        help="Robust outlier detection: 'mad', 'iqr', 'adj_iqr', or 'std'"
    )
    group_detection.add_argument(
        '--percentile', type=float,
        help="Percentile trimming: remove values above this percentile (0–100)"
    )

    # Robust-mode parameters
    parser.add_argument(
        '--mad-threshold', type=float, default=3.5,
        help="Modified-Z cutoff if using --stat-method mad (default 3.5)"
    )
    parser.add_argument(
        '--iqr-multiplier', type=float, default=1.5,
        help="IQR multiplier if using --stat-method iqr or adj_iqr (default 1.5)"
    )
    parser.add_argument(
        '--std-threshold', type=float, default=3.0,
        help="Z-score cutoff if using --stat-method std (default 3.0)"
    )

    # Optional log-transform
    parser.add_argument(
        '--log-transform', action='store_true',
        help="Apply log(diffs + δ) before robust outlier detection (δ=1e-8)"
    )

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # Determine mode and validate parameters
    if args.threshold is not None:
        mode = 'threshold'
    elif args.percentile is not None:
        mode = 'percentile'
    else:
        mode = args.stat_method

    try:
        _validate_cutoff(mode, args.threshold, args.mad_threshold, args.iqr_multiplier,
                         args.std_threshold, args.percentile)
    except ValueError as error:
        parser.error(str(error))

    options = dict(
        method=args.method, mode=mode, threshold=args.threshold,
        mad_threshold=args.mad_threshold, iqr_multiplier=args.iqr_multiplier,
        std_threshold=args.std_threshold, percentile=args.percentile,
        log_transform=args.log_transform,
    )
    if args.input:
        if not args.output:
            parser.error("--output is required when using --input")
        position_filter(args.input, args.output, **options)
    else:
        if not args.output_dir:
            parser.error("--output-dir is required when using --input-dir")
        files = sorted(Path(args.input_dir).glob("*.csv"))
        if not files:
            parser.error(f"No CSV files found in {args.input_dir}")
        logging.info("Found %d CSV(s) in %s", len(files), args.input_dir)
        for infile in files:
            position_filter(infile, Path(args.output_dir) / infile.name, **options)


if __name__ == "__main__":
    main()
