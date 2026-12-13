#!/usr/bin/env python3
"""
likelihood_filter.py

Filters DeepLabCut data based on likelihood scores.
Low likelihood values result in NaNs in coordinate columns; likelihood values are retained.
Supports single-file or batch-directory processing.
Use --threshold or --percentile as a default for all bodyparts. Repeat
--threshold-per BODYPART=VAL or --percentile-per BODYPART=N to override it.
Without a default, only the named bodyparts are filtered.

--summary-csv records the cutoff for percentile rules and the percentage
of frames below the cutoff for fixed thresholds.

Usage:
    # Single-file mode, remove lowest 10% with summary
    python likelihood_filter.py \
        --input data.csv \
        --output filtered.csv \
        --percentile 10 \
        --summary-csv summary.csv

    # Batch mode, fixed threshold with summary
    python likelihood_filter.py \
        --input-dir path/in/ \
        --output-dir path/out/ \
        --threshold 0.6 \
        --summary-csv summary.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import pandas as pd


def _cutoff(value: str, maximum: int) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from None
    if not 0 <= number <= maximum:
        raise argparse.ArgumentTypeError(f"expected a value between 0 and {maximum}")
    return number


def _bodypart_cutoff(spec: str, maximum: int) -> tuple[str, float]:
    name, _, value = spec.partition('=')
    if not name.strip() or not value.strip() or '=' in value:
        raise argparse.ArgumentTypeError("expected BODYPART=VALUE")
    return name.strip(), _cutoff(value, maximum)


def likelihood_filter(input_file: str, output_file: str,
                      threshold: float = None,
                      percentile: float = None,
                      summary: list = None, *,
                      threshold_per: dict[str, float] | None = None,
                      percentile_per: dict[str, float] | None = None):
    """Mask coordinates using bodypart-specific rules before any global default."""
    logging.info("Loading data from %s", input_file)
    data = pd.read_csv(input_file, dtype={'frame': str})
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    likelihood_cols = [col for col in data.columns if col.endswith('_likelihood')]
    if not likelihood_cols:
        logging.warning("No likelihood columns found in %s. Saving unchanged.", input_file)
        data.to_csv(output_file, index=False)
        return

    threshold_per = threshold_per or {}
    percentile_per = percentile_per or {}
    for name in sorted(threshold_per.keys() | percentile_per.keys()):
        if f"{name}_likelihood" not in data:
            logging.warning("No likelihood column for %s in %s. Skipping this bodypart.", name, input_file)

    for col in likelihood_cols:
        base = col[:-len('_likelihood')]
        fixed, pct = threshold, percentile
        if base in threshold_per:
            if base in percentile_per:
                logging.warning("Both rules specified for %s. Using --threshold-per.", base)
            fixed, pct = threshold_per[base], None
        elif base in percentile_per:
            fixed, pct = None, percentile_per[base]

        if pct is not None:
            cutoff = data[col].quantile(pct / 100.0)
            logging.info("Applying percentile %.2f on %s (threshold=%.4f)", pct, col, cutoff)
        elif fixed is not None:
            cutoff = fixed
            logging.info("Applying fixed threshold on %s (threshold=%.4f)", col, cutoff)
        else:
            continue

        mask = data[col] < cutoff
        if summary is not None:
            summary.append({'file': Path(input_file).name,
                            'bodypart': base,
                            'value': cutoff if pct is not None else mask.mean() * 100})

        if not mask.any():
            continue
        for suffix in ['_x', '_y']:
            coord_col = f"{base}{suffix}"
            if coord_col in data.columns:
                data.loc[mask, coord_col] = pd.NA

    logging.info("Saving filtered data to %s", output_file)
    data.to_csv(output_file, index=False)


def process_file(input_path: str, output_dir: str,
                 threshold: float = None,
                 percentile: float = None,
                 summary: list = None, *,
                 threshold_per: dict[str, float] | None = None,
                 percentile_per: dict[str, float] | None = None):
    process_file_name = Path(input_path).name
    out_path = Path(output_dir) / process_file_name
    likelihood_filter(str(input_path), str(out_path), threshold=threshold,
                      percentile=percentile, summary=summary,
                      threshold_per=threshold_per, percentile_per=percentile_per)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Filter DeepLabCut data by likelihood in single or batch mode. "
                    "Without a global default, only named bodyparts are filtered."
    )
    io_group = parser.add_mutually_exclusive_group(required=True)
    io_group.add_argument('--input', help="Single CSV input path.")
    io_group.add_argument('--input-dir', help="Directory of CSVs to process.")
    parser.add_argument('--output', help="Output path for single CSV.")
    parser.add_argument('--output-dir', help="Directory to save batch outputs.")
    parser.add_argument('--summary-csv', help="Path to save summary CSV.")

    filt_group = parser.add_mutually_exclusive_group()
    filt_group.add_argument('--threshold', type=lambda s: _cutoff(s, 1),
                            help="Default likelihood threshold (0 to 1).")
    filt_group.add_argument('--percentile', type=lambda s: _cutoff(s, 100),
                            help="Default percentile per bodypart (0 to 100).")
    parser.add_argument('--threshold-per', action='append', default=[], metavar='BODYPART=VAL',
                        type=lambda s: _bodypart_cutoff(s, 1),
                        help="Fixed threshold for one bodypart (0 to 1). Repeatable. "
                             "Takes precedence over --percentile-per for the same bodypart.")
    parser.add_argument('--percentile-per', action='append', default=[], metavar='BODYPART=N',
                        type=lambda s: _bodypart_cutoff(s, 100),
                        help="Percentile for one bodypart (0 to 100). Repeatable.")

    args = parser.parse_args(argv)
    if (args.threshold is None and args.percentile is None
            and not args.threshold_per and not args.percentile_per):
        parser.error("provide --threshold, --percentile, --threshold-per or --percentile-per")
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    summary = [] if args.summary_csv else None
    options = {
        'threshold': args.threshold,
        'percentile': args.percentile,
        'threshold_per': dict(args.threshold_per),
        'percentile_per': dict(args.percentile_per),
        'summary': summary,
    }

    summary_path = Path(args.summary_csv).resolve() if args.summary_csv else None
    if args.input:
        if not args.output:
            parser.error('--output is required with --input')
        paths = [(Path(args.input), Path(args.output))]
    else:
        if not args.output_dir:
            parser.error('--output-dir is required with --input-dir')
        paths = [(src, Path(args.output_dir) / src.name)
                 for src in sorted(Path(args.input_dir).glob("*.csv"))]
        if not paths:
            parser.error(f"No CSV files found in {args.input_dir}")

    # Check all paths before writing the first file in the batch.
    if summary_path and any(path.resolve() == summary_path for pair in paths for path in pair):
        parser.error('--summary-csv must be separate from the input and filtered CSVs')
    for source, target in paths:
        likelihood_filter(source, target, **options)

    # Write summary CSV if requested
    if args.summary_csv:
        if summary:
            df = pd.DataFrame(summary)
            wide = df.pivot(index='file', columns='bodypart', values='value').reset_index()
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            wide.to_csv(args.summary_csv, index=False)
            logging.info("Summary CSV saved to %s", args.summary_csv)
        else:
            logging.error(
                "Summary was requested but no likelihood data was collected. "
                "Check that the requested bodyparts have matching '_likelihood' columns."
            )
            sys.exit(1)

if __name__ == '__main__':
    main()
