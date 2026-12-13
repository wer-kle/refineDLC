#!/usr/bin/env python3
"""
Trajectory plotting utilities for DeepLabCut single-row-header CSVs.

This CLI reads DeepLabCut CSV files with columns named:
  <bodypart>_x, <bodypart>_y, <bodypart>_likelihood
and produces:
  - Displacement-over-time plots (pixels per frame)
  - 2D XY trajectory plots (pixel coordinates)
for one or more bodyparts.

Use --bodyparts all to infer the bodyparts in each file.
If neither --plot-displacement nor --plot-trajectory is provided, both are produced.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure


# ---- Plot styling constants ----
LABEL_FONTSIZE = 14
TICK_FONTSIZE = 12
TITLE_FONTSIZE = 16
LINEWIDTH = 2.0


def parse_arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate displacement-over-time and/or 2D XY trajectory plots for specified bodyparts "
            "from DeepLabCut single-row-header CSV files."
        )
    )
    group_input = parser.add_mutually_exclusive_group(required=True)
    group_input.add_argument("--input", help="Path to a single DLC CSV file.")
    group_input.add_argument("--input-dir", help="Path to a directory containing DLC CSV files.")
    parser.add_argument(
        "--bodyparts",
        required=True,
        help="Comma-separated bodypart names before the '_x'/'_y' suffixes, "
             "or 'all' to infer them from each file.",
    )
    parser.add_argument("--color", default="blue", help="Matplotlib color name or hex code for lines.")
    parser.add_argument("--plot-displacement", action="store_true", help="Generate only displacement plots.")
    parser.add_argument("--plot-trajectory", action="store_true", help="Generate only 2D XY trajectory plots.")
    parser.add_argument("--output-dir", required=True, help="Directory to save plots in (created if missing).")
    args = parser.parse_args(argv)
    if not is_color_like(args.color):
        parser.error(f"Invalid Matplotlib color: {args.color!r}")
    if not any(name.strip() for name in args.bodyparts.split(",")):
        parser.error("--bodyparts requires at least one name or 'all'")
    if args.input_dir and not os.path.isdir(args.input_dir):
        parser.error(f"Input directory does not exist: {args.input_dir}")
    return args


def load_dlc_data(csv_path: str) -> pd.DataFrame:
    """Load a DLC CSV with a single-row header. Expect <bodypart>_x, <bodypart>_y, <bodypart>_likelihood."""
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CSV has no rows: {csv_path}")
    return df


def compute_displacement(df: pd.DataFrame, bodypart: str) -> np.ndarray:
    """Compute Euclidean displacement between consecutive frames for a given bodypart."""
    x_col = f"{bodypart}_x"
    y_col = f"{bodypart}_y"
    if x_col not in df.columns or y_col not in df.columns:
        raise KeyError(f"Missing required columns for bodypart '{bodypart}': '{x_col}', '{y_col}'")
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    return np.hypot(np.diff(x), np.diff(y))


def plot_displacement(displacement: np.ndarray, bodypart: str, color: str, out_path: str) -> None:
    fig = Figure()
    ax = fig.subplots()
    ax.plot(np.arange(1, len(displacement) + 1), displacement, linewidth=LINEWIDTH, label=bodypart, color=color)
    ax.set_xlabel("Frame", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Displacement (pixels/frame)", fontsize=LABEL_FONTSIZE)
    ax.set_title(f"Displacement over time — {bodypart}", fontsize=TITLE_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.legend(fontsize=TICK_FONTSIZE)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)


def plot_xy_trajectory(df: pd.DataFrame, bodypart: str, color: str, out_path: str) -> None:
    x = df[f"{bodypart}_x"].to_numpy(dtype=float)
    y = df[f"{bodypart}_y"].to_numpy(dtype=float)
    fig = Figure()
    ax = fig.subplots()
    ax.plot(x, y, linewidth=LINEWIDTH, label=bodypart, color=color)
    valid = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    if valid.size:
        ax.scatter(x[valid[0]], y[valid[0]], s=30, label="first valid", zorder=3)
    if valid.size > 1:
        ax.scatter(x[valid[-1]], y[valid[-1]], s=30, label="last valid", zorder=3)
    ax.set_xlabel("X (pixels)", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Y (pixels)", fontsize=LABEL_FONTSIZE)
    ax.set_title(f"XY trajectory — {bodypart}", fontsize=TITLE_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.legend(fontsize=TICK_FONTSIZE)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)


def infer_bodyparts_from_columns(df: pd.DataFrame) -> list[str]:
    """Infer names from either coordinate suffix, preserving internal underscores."""
    return sorted({col[:-2] for col in df.columns if col.endswith(("_x", "_y"))})


def process_file(
    csv_path: str,
    bodyparts: list[str] | None,
    color: str,
    make_disp: bool,
    make_traj: bool,
    output_dir: str,
) -> bool:
    """Plot all requested coordinate pairs present in this file and report success."""
    df = load_dlc_data(csv_path)
    base = os.path.splitext(os.path.basename(csv_path))[0]
    if bodyparts is None:
        bodyparts = infer_bodyparts_from_columns(df)
    saved = False
    for bp in bodyparts:
        if f"{bp}_x" not in df or f"{bp}_y" not in df:
            print(f"[{base}] Skipping '{bp}': missing x or y coordinates.", file=sys.stderr)
            continue
        bp_safe = bp.replace(" ", "_").replace("/", "_").replace("\\", "_")
        if make_disp:
            disp = compute_displacement(df, bp)
            out = os.path.join(output_dir, f"{base}_{bp_safe}_displacement.png")
            plot_displacement(disp, bp, color, out)
            print(f"Saved: {out}")
            saved = True
        if make_traj:
            out = os.path.join(output_dir, f"{base}_{bp_safe}_xy_trajectory.png")
            plot_xy_trajectory(df, bp, color, out)
            print(f"Saved: {out}")
            saved = True
    return saved


def main(argv=None) -> None:
    args = parse_arguments(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    make_disp = args.plot_displacement or not args.plot_trajectory
    make_traj = args.plot_trajectory or not args.plot_displacement

    if args.input:
        csv_files = [args.input]
    else:
        csv_files = [
            os.path.join(args.input_dir, f)
            for f in sorted(os.listdir(args.input_dir))
            if f.lower().endswith(".csv") and os.path.isfile(os.path.join(args.input_dir, f))
        ]
        if not csv_files:
            raise SystemExit(f"No CSV files found in: {args.input_dir}")

    bodyparts = None
    if args.bodyparts.strip().lower() != "all":
        bodyparts = [bp.strip() for bp in args.bodyparts.split(",") if bp.strip()]

    saved = False
    failed = False
    for csv_path in csv_files:
        try:
            if process_file(csv_path, bodyparts, args.color, make_disp, make_traj, args.output_dir):
                saved = True
        except (OSError, ValueError) as exc:
            print(f"Error processing '{csv_path}': {exc}", file=sys.stderr)
            failed = True
    if failed:
        raise SystemExit(1)
    if not saved:
        raise SystemExit("No plots generated. Check the bodypart names and x/y columns.")


if __name__ == "__main__":
    main()
