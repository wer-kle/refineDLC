#!/usr/bin/env python3
"""
interpolate.py

Interpolates missing data points in DeepLabCut coordinate data.
Fills only gaps bounded by observed coordinates and no longer than the user-defined maximum.
Supports single-file or batch-directory processing, with diagnostic logging of NaN counts before and after.

Usage:
    # Single-file mode
    python interpolate.py \
        --input position_filtered.csv \
        --output interpolated_data.csv \
        --method cubic \
        --max-gap 5

    # Batch-directory mode
    python interpolate.py \
        --input-dir path/to/position_filtered_csvs/ \
        --output-dir path/to/interpolated_csvs/ \
        --method cubic \
        --max-gap 5
"""

import argparse
import glob
import logging
import math
import os
from pathlib import Path

import pandas as pd


def interpolate_data(input_file: str, output_file: str, method: str, max_gap: int, selected_bodyparts: list[str] | None = None, displacement_threshold: float | None = None):
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative")
    if displacement_threshold is not None and (
        not math.isfinite(displacement_threshold) or displacement_threshold < 0
    ):
        raise ValueError("displacement_threshold must be finite and non-negative")
    logging.info("=== interpolate_data start for %s ===", input_file)
    try:
        data = pd.read_csv(input_file, dtype={'frame': str})
    except Exception as e:
        logging.error("Failed to load input file %s: %s", input_file, e)
        raise
    coord_columns = [col for col in data.columns if col.endswith(('_x', '_y'))]
    if selected_bodyparts:
        selected = set(selected_bodyparts)
        for bp in sorted(selected - {col[:-2] for col in coord_columns}):
            logging.warning("No coordinates for %s in %s. Skipping this bodypart.", bp, input_file)
        coord_columns = [col for col in coord_columns if col[:-2] in selected]
    data_interpolated = data.copy()

    for col in coord_columns:
        series = data[col]
        missing = series.isna()
        before_nans = missing.sum()
        logging.info("Column '%s': %d NaNs before interpolation", col, before_nans)
        if not before_nans or max_gap == 0:
            continue

        # Measure each complete gap between observed row positions. Unbounded
        # gaps have a missing endpoint, so their lengths fail the comparison.
        observed = series.index.to_series().where(~missing)
        gap_length = observed.bfill() - observed.ffill() - 1
        eligible = missing & (gap_length <= max_gap)
        if not eligible.any():
            continue

        use_method = method
        valid_count = len(series) - before_nans
        if method in ('cubic', 'spline') and valid_count < 4:
            logging.warning(
                "Column %s has only %d valid points; falling back to linear interpolation.",
                col, valid_count
            )
            use_method = 'linear'

        logging.info(
            "Interpolating column %s with method '%s' and max_gap=%d",
            col, use_method, max_gap
        )

        options = {'order': 3} if use_method == 'spline' else {}
        estimates = series.interpolate(method=use_method, limit_area='inside', **options)
        interp_series = series.mask(eligible, estimates)

        after_nans = interp_series.isna().sum()
        logging.info("Column '%s': %d NaNs after interpolation", col, after_nans)

        data_interpolated[col] = interp_series

    # A jump can occur on either side of an estimate. Never discard measurements
    # from the input when rejecting interpolated coordinates.
    if displacement_threshold is not None:
        for bp in set(col.rsplit('_', 1)[0] for col in coord_columns if col.endswith('_x')):
            x_col = f"{bp}_x"
            y_col = f"{bp}_y"
            if x_col in data_interpolated and y_col in data_interpolated:
                dx = data_interpolated[x_col].diff()
                dy = data_interpolated[y_col].diff()
                displacement = (dx ** 2 + dy ** 2) ** 0.5
                jump = displacement > displacement_threshold
                adjacent = jump | jump.shift(-1, fill_value=False)
                for col in (x_col, y_col):
                    reject = adjacent & data[col].isna() & data_interpolated[col].notna()
                    if reject.any():
                        data_interpolated.loc[reject, col] = float('nan')
                        logging.info("Column %s: rejected %d estimates above displacement limit", col, reject.sum())

    logging.info("Saving interpolated data to %s", output_file)
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    data_interpolated.to_csv(output_file, index=False)
    logging.info("=== interpolate_data end for %s ===", input_file)


def process_file(input_path: str, output_dir: str, method: str, max_gap: int, selected_bodyparts: list[str] | None = None, displacement_threshold: float | None = None):
    filename = Path(input_path).name
    output_path = Path(output_dir) / filename
    interpolate_data(str(input_path), str(output_path), method, max_gap, selected_bodyparts, displacement_threshold)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Interpolate missing data points in DeepLabCut data (single-file or batch) with diagnostics."
    )
    parser.add_argument(
        '--displacement-threshold', type=float,
        help="Reject interpolated coordinates adjacent to a larger displacement. Keep observed values."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input', help="Path to a single position-filtered CSV file.")
    group.add_argument('--input-dir', help="Directory containing position-filtered CSV files.")

    parser.add_argument('--output', help="Path to save a single output CSV.")
    parser.add_argument('--output-dir', help="Directory to save batch output CSVs.")
    parser.add_argument(
        '--method',
        choices=['zero', 'linear', 'slinear', 'cubic', 'spline'],
        default='linear',
        help="Interpolation method (zero, linear, slinear, cubic, or spline; default: linear)."
    )
    parser.add_argument(
        '--max-gap', '--max_gap', type=int, default=5,
        help="Maximum length of an interior gap to fill (default: 5)."
    )
    parser.add_argument(
        '--bodyparts', nargs='+',
        help="Bodypart names separated by spaces or commas (default: all)."
    )
    args = parser.parse_args(argv)
    if args.max_gap < 0:
        parser.error('--max-gap must be non-negative')
    if args.displacement_threshold is not None and (
        not math.isfinite(args.displacement_threshold) or args.displacement_threshold < 0
    ):
        parser.error('--displacement-threshold must be finite and non-negative')
    if args.bodyparts:
        args.bodyparts = [bp.strip() for item in args.bodyparts for bp in item.split(',') if bp.strip()]
        if not args.bodyparts:
            parser.error('--bodyparts requires at least one name')

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    if args.input:
        if not args.output:
            parser.error('--output is required when using --input')
        interpolate_data(args.input, args.output, args.method, args.max_gap, args.bodyparts, args.displacement_threshold)
    else:
        if not args.output_dir:
            parser.error('--output-dir is required when using --input-dir')
        pattern = os.path.join(args.input_dir, '*.csv')
        files = glob.glob(pattern)
        if not files:
            parser.error(f"No CSV files found in {args.input_dir}")
        os.makedirs(args.output_dir, exist_ok=True)
        logging.info("Found %d CSV files in %s", len(files), args.input_dir)
        for input_path in files:
            logging.info("Processing file %s", input_path)
            process_file(input_path, args.output_dir, args.method, args.max_gap, args.bodyparts, args.displacement_threshold)


if __name__ == "__main__":
    main()
