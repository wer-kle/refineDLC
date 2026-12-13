#!/usr/bin/env python3
"""
Plot frame-to-frame displacement time series from DeepLabCut single-row-header CSVs.

Expected columns per bodypart: <bodypart>_x, <bodypart>_y, and optionally <bodypart>_likelihood.
The tool can overlay multiple bodyparts in a single figure or emit one figure per bodypart.
"""
import argparse
import os
import sys
from typing import List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LABEL_FONTSIZE = 14
TICK_FONTSIZE = 12
TITLE_FONTSIZE = 16
LINEWIDTH = 2.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot frame-to-frame displacement for specified bodyparts from DLC single-row CSVs."
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", help="Path to a single DLC CSV file.")
    g.add_argument("--input-dir", help="Path to a directory containing DLC CSV files.")
    p.add_argument("--bodyparts", required=True,
                   help="Comma-separated list of bodypart names (before '_x'/'_y').")
    p.add_argument("--output-dir", required=True, help="Directory to save PNG plots.")
    p.add_argument("--min-likelihood", type=float, default=None,
                   help="If provided, frames with likelihood < threshold for a bodypart are masked before differencing.")
    p.add_argument("--moving-average", type=int, default=0,
                   help="Trailing mean over complete windows of this many frames (0 disables smoothing).")
    p.add_argument("--per-bodypart", action="store_true",
                   help="Emit one PNG per bodypart instead of an overlay figure.")
    p.add_argument("--cumulative", action="store_true",
                   help="Plot the cumulative sum of observed displacements in pixels, before smoothing.")
    p.add_argument("--color-cycle", default=None,
                   help="Optional comma-separated list of matplotlib colors to cycle for bodyparts (overlay mode).")
    args = p.parse_args()
    if args.moving_average < 0:
        p.error("--moving-average must be nonnegative")
    if args.min_likelihood is not None and not 0 <= args.min_likelihood <= 1:
        p.error("--min-likelihood must be between 0 and 1")
    return args


def _series_displacement(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dx = np.diff(x)
    dy = np.diff(y)
    return np.sqrt(dx * dx + dy * dy)


def _moving_average(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    # Keep the end frame of each window aligned with the original time series.
    # Missing displacements affect only the windows that contain them.
    return pd.Series(a).rolling(k).mean().to_numpy()


def compute_displacements(df: pd.DataFrame, bodyparts: List[str], min_likelihood: float | None) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for bp in bodyparts:
        x_col, y_col, l_col = f"{bp}_x", f"{bp}_y", f"{bp}_likelihood"
        if x_col not in df.columns or y_col not in df.columns:
            raise KeyError(f"Missing columns for bodypart '{bp}': '{x_col}', '{y_col}'")
        x = df[x_col].to_numpy(dtype=float)
        y = df[y_col].to_numpy(dtype=float)
        if min_likelihood is not None and l_col in df.columns:
            low = df[l_col].to_numpy(dtype=float) < min_likelihood
            x = x.copy()
            y = y.copy()
            x[low] = np.nan
            y[low] = np.nan
        disp = _series_displacement(x, y)
        out[bp] = disp
    return out


def _plot(displacements, out_path, title, moving_average, cumulative, color_cycle=None):
    colors = [c.strip() for c in color_cycle or [] if c.strip()]
    fig, ax = plt.subplots()
    try:
        total_ax = ax.twinx() if cumulative else None
        lines = []
        for i, (bp, disp) in enumerate(displacements.items()):
            frames = np.arange(1, len(disp) + 1)
            series = _moving_average(disp, moving_average)
            color = colors[i % len(colors)] if colors else None
            line, = ax.plot(frames, series, linewidth=LINEWIDTH, label=bp, color=color)
            lines.append(line)
            if cumulative:
                # Sum only measured steps. Leave a visible break at missing frames.
                total = pd.Series(disp).cumsum()
                lines.extend(total_ax.plot(frames, total, linewidth=LINEWIDTH, linestyle=":",
                                           label=f"{bp} (cumulative)", color=line.get_color()))

        ax.set_xlabel("Frame", fontsize=LABEL_FONTSIZE)
        ax.set_ylabel("Displacement (pixels/frame)", fontsize=LABEL_FONTSIZE)
        ax.tick_params(labelsize=TICK_FONTSIZE)
        if cumulative:
            total_ax.set_ylabel("Cumulative displacement (pixels)", fontsize=LABEL_FONTSIZE)
            total_ax.tick_params(labelsize=TICK_FONTSIZE)
        if moving_average > 1:
            title += f" [MA={moving_average}]"
        ax.set_title(f"Displacement — {title}", fontsize=TITLE_FONTSIZE)
        # The main axis cannot detect overlaps with lines on the second axis.
        fig.legend(handles=lines, loc="upper center", bbox_to_anchor=(0.5, 0),
                   ncol=min(2, len(lines)), fontsize=TICK_FONTSIZE, frameon=False)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_overlay(displacements: Dict[str, np.ndarray], base_name: str, out_dir: str,
                 moving_average: int = 0, cumulative: bool = False,
                 color_cycle: List[str] | None = None) -> str:
    out_path = os.path.join(out_dir, f"{base_name}_displacement_overlay.png")
    _plot(displacements, out_path, "overlay", moving_average, cumulative, color_cycle)
    return out_path


def plot_per_bodypart(displacements: Dict[str, np.ndarray], base_name: str, out_dir: str,
                      moving_average: int = 0, cumulative: bool = False) -> list[str]:
    out_paths: list[str] = []
    for bp, disp in displacements.items():
        safe_name = bp.replace("/", "_").replace("\\", "_")
        out_path = os.path.join(out_dir, f"{base_name}_{safe_name}_displacement.png")
        _plot({bp: disp}, out_path, bp, moving_average, cumulative)
        out_paths.append(out_path)
    return out_paths


def main() -> None:
    args = parse_args()
    bodyparts = [b.strip() for b in args.bodyparts.split(",") if b.strip()]
    if not bodyparts:
        raise SystemExit("--bodyparts requires at least one name")
    if args.input:
        files = [args.input]
    else:
        if not os.path.isdir(args.input_dir):
            raise SystemExit(f"Input directory not found: {args.input_dir}")
        files = sorted(os.path.join(args.input_dir, f) for f in os.listdir(args.input_dir)
                       if f.lower().endswith(".csv"))
        if not files:
            raise SystemExit(f"No CSV files found in: {args.input_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    failed = False
    for csv_path in files:
        try:
            df = pd.read_csv(csv_path)
            if len(df) < 2:
                raise ValueError("Displacement requires at least two frames")
            if args.moving_average > len(df) - 1:
                raise ValueError("--moving-average exceeds the number of displacements")
            displacements = compute_displacements(df, bodyparts, args.min_likelihood)
            base = os.path.splitext(os.path.basename(csv_path))[0]
            if args.per_bodypart:
                outs = plot_per_bodypart(displacements, base, args.output_dir,
                                         moving_average=args.moving_average, cumulative=args.cumulative)
                for p in outs:
                    print(f"Saved: {p}")
            else:
                colors = args.color_cycle.split(",") if args.color_cycle else None
                outp = plot_overlay(displacements, base, args.output_dir,
                                    moving_average=args.moving_average, cumulative=args.cumulative,
                                    color_cycle=colors)
                print(f"Saved: {outp}")
        except Exception as e:
            print(f"Error processing '{csv_path}': {e}", file=sys.stderr)
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
