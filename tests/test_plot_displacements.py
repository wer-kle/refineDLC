import os
import subprocess
import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
from refinedlc import plot_displacements as plots


@pytest.fixture
def data(tmp_path):
    source = tmp_path / "walk.csv"
    pd.DataFrame({
        "withers_x": range(6), "withers_y": range(6),
        "stifle_x": range(10, 16), "stifle_y": range(20, 26),
        "stifle_likelihood": [1, 0.2, 1, 1, 1, 1],
    }).to_csv(source, index=False)
    return source


def run_cli(source, outdir, *options):
    return subprocess.run(
        [sys.executable, plots.__file__,
         "--input-dir" if source.is_dir() else "--input", str(source),
         "--bodyparts", "withers,stifle", "--output-dir", str(outdir), *options],
        env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True, text=True,
    )


def test_compute_and_cli_overlay(data, tmp_path):
    df = pd.read_csv(data)
    disps = plots.compute_displacements(df, ["withers", "stifle"], min_likelihood=None)
    for values in disps.values():
        np.testing.assert_allclose(values, np.full(5, np.sqrt(2)))
    masked = plots.compute_displacements(df, ["stifle"], min_likelihood=0.5)
    np.testing.assert_allclose(masked["stifle"], [np.nan, np.nan] + [np.sqrt(2)] * 3)
    assert df.stifle_x.notna().all()

    outdir = tmp_path / "plots"
    result = run_cli(data, outdir)
    assert result.returncode == 0, result.stderr
    assert (outdir / "walk_displacement_overlay.png").read_bytes().startswith(b"\x89PNG")


def test_cli_per_bodypart_and_ma(data, tmp_path):
    outdir = tmp_path / "plots"
    result = run_cli(data, outdir, "--per-bodypart", "--moving-average", "3", "--cumulative")
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in outdir.glob("*.png")) == [
        "walk_stifle_displacement.png", "walk_withers_displacement.png"
    ]


def test_window_recovers_after_gap_and_total_uses_original_distances(tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig",
                        lambda fig, *args, **kwargs: figures.append(fig))
    plots.plot_overlay({"withers": np.array([1, 3, np.nan, 2, 8, 4])}, "walk", tmp_path,
                       moving_average=2, cumulative=True)
    rate, total = figures[0].axes
    np.testing.assert_array_equal(rate.lines[0].get_xdata(), [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(rate.lines[0].get_ydata(), [np.nan, 2, np.nan, np.nan, 5, 6])
    np.testing.assert_allclose(total.lines[0].get_ydata(), [1, 4, np.nan, 6, 14, 18])


def test_cli_no_input_files(tmp_path):
    result = run_cli(tmp_path, tmp_path / "plots")
    assert result.returncode != 0
    assert "No CSV files" in result.stderr


def test_cli_reports_failed_files_but_continues_batch(data, tmp_path):
    (tmp_path / "bad.csv").write_text("other_x,other_y\n1,2\n3,4\n")
    outdir = tmp_path / "plots"
    result = run_cli(tmp_path, outdir)
    assert result.returncode != 0
    assert "bad.csv" in result.stderr
    assert (outdir / "walk_displacement_overlay.png").exists()
