#!/usr/bin/env python3
"""Flatten DeepLabCut coordinates, optionally invert y, remove zero frames and exclude bodyparts."""

import argparse
import csv
from itertools import islice
import logging
from pathlib import Path

import pandas as pd


def _read_coordinates(input_file):
    """Read a flat CSV or the three header rows of a single-animal DLC export."""
    with open(input_file, encoding="utf-8-sig", newline="") as src:
        rows = list(islice(csv.reader(src), 3))
    if not rows or not rows[0]:
        raise ValueError(f"Missing CSV header in {input_file}")

    columns = [name.strip() for name in rows[0]]
    header_rows = 1
    labels = [row[0].strip().lower() for row in rows[:2] if row]
    if labels == ["scorer", "individuals"]:
        raise ValueError(f"Multi-animal header in {input_file}. Export one animal at a time.")
    flat = any(name.lower().endswith(("_x", "_y")) for name in columns)
    if labels == ["scorer", "bodyparts"] or not flat:
        if (len(rows) < 3 or any(len(row) != len(columns) for row in rows)
                or not any(c.strip().lower() in ("x", "y") for c in rows[2])):
            raise ValueError(f"Expected flat x/y columns or a three-row DLC header in {input_file}")
        header_rows = 3
        columns = [f"{bp.strip()}_{coord.strip().lower()}"
                   for bp, coord in zip(rows[1], rows[2])]
        # The leading scorer/bodyparts/coords labels describe the frame index.
        if rows[2][0].strip().lower() in ("coords", "frame", ""):
            columns[0] = "frame"
    elif not columns[0]:
        columns[0] = "frame"

    if len(set(columns)) != len(columns):
        raise ValueError(f"Duplicate columns in {input_file}. Use a single scorer and animal.")
    return pd.read_csv(input_file, names=columns, skiprows=header_rows, dtype={"frame": str})


def clean_coordinates(input_file: str, output_file: str, exclude_parts: str = "",
                      *, invert_y: bool = True):
    logging.info("Loading DLC data from %s", input_file)
    df = _read_coordinates(input_file)
    coord_cols = [c for c in df.columns if c.lower().endswith(("_x", "_y"))]
    for col in coord_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        df[col] = -values if invert_y and col.lower().endswith("_y") else values

    # Test all tracked coordinates before exclusions. Missing data is not zero.
    zero_mask = (df[coord_cols].abs() < 1e-9).all(axis=1)
    df = df.loc[~zero_mask].copy()
    logging.info("Removed %d all-zero coordinate rows", zero_mask.sum())

    if exclude_parts:
        parts = {p.strip() for p in exclude_parts.split(",") if p.strip()}
        drops = [c for c in df.columns if c.lower().endswith(("_x", "_y", "_likelihood"))
                 and c.rsplit("_", 1)[0] in parts]
        df.drop(columns=drops, inplace=True)

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    logging.info("Saved cleaned data to %s", output_file)


def process_file(inf, out_dir, exclude_parts, *, invert_y=True):
    name = Path(inf).name
    clean_coordinates(inf, str(Path(out_dir) / name), exclude_parts, invert_y=invert_y)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Clean DeepLabCut CSVs (invert y, drop zeros, exclude parts)."
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", help="Single input CSV")
    g.add_argument("--input-dir", help="Directory of CSVs")

    p.add_argument("--output", help="Single output CSV (with --input)")
    p.add_argument("--output-dir", help="Output directory (with --input-dir)")
    p.add_argument("--exclude", default="", help="Comma-sep list of bodyparts")
    p.add_argument("--no-invert-y", dest="invert_y", action="store_false",
                   help="Keep original y coordinates (default: multiply y by -1).")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.input:
        if not args.output:
            p.error("--output is required with --input")
        clean_coordinates(args.input, args.output, args.exclude, invert_y=args.invert_y)
    else:
        if not args.output_dir:
            p.error("--output-dir is required with --input-dir")
        files = sorted(Path(args.input_dir).glob("*.csv"))
        if not files:
            p.error(f"No CSV files found in {args.input_dir}")
        for f in files:
            process_file(f, args.output_dir, args.exclude, invert_y=args.invert_y)


if __name__ == "__main__":
    main()
