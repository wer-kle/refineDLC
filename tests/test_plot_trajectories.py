import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from matplotlib.image import imread

from refinedlc import plot_trajectories as plots


@pytest.fixture
def tracks(tmp_path):
    source = tmp_path / "tracks.csv"
    pd.DataFrame({
        "withers_x": [1, 2, 3],
        "withers_y": [3, 4, 5],
        "withers_likelihood": [0.99, 0.89, 0.95],
        "left_stifle_x": [0, 3, 3],
        "left_stifle_y": [0, 4, 4],
    }).to_csv(source, index=False)
    return source


def test_compute_displacement(tracks):
    df = plots.load_dlc_data(tracks)
    np.testing.assert_allclose(plots.compute_displacement(df, "withers"), [np.sqrt(2)] * 2)
    np.testing.assert_allclose(plots.compute_displacement(df, "left_stifle"), [5, 0])
    # Do not connect observations across missing frames.
    df.loc[1, "withers_x"] = np.nan
    assert np.isnan(plots.compute_displacement(df, "withers")).all()


def test_cli_generates_displacement_pngs(tracks, tmp_path):
    out = tmp_path / "plots"
    subprocess.run([
        sys.executable, plots.__file__, "--input", str(tracks),
        "--bodyparts", "withers,left_stifle", "--output-dir", str(out),
        "--plot-displacement",
    ], check=True)
    assert {p.name for p in out.iterdir()} == {
        "tracks_withers_displacement.png", "tracks_left_stifle_displacement.png",
    }
    for path in out.iterdir():
        image = imread(path)
        assert image.ndim == 3 and image.min() < image.max()


def test_default_plots_and_safe_filenames(tmp_path):
    source = tmp_path / "track.csv"
    source.write_text("left/right_x,left/right_y\n1,2\n3,4\n")
    out = tmp_path / "plots"
    plots.main(["--input", str(source), "--bodyparts", "left/right", "--output-dir", str(out)])
    assert {p.name for p in out.iterdir()} == {
        "track_left_right_displacement.png", "track_left_right_xy_trajectory.png",
    }


def test_trajectory_markers_use_complete_pairs(monkeypatch, tmp_path):
    figures = []
    monkeypatch.setattr(plots.Figure, "savefig", lambda fig, *a, **kw: figures.append(fig))
    df = pd.DataFrame({"leg_x": [1, 2, 3, np.nan], "leg_y": [np.nan, 4, 5, 6]})
    plots.plot_xy_trajectory(df, "leg", "blue", tmp_path / "plot.png")
    start, end = figures[0].axes[0].collections
    np.testing.assert_allclose(start.get_offsets(), [[2, 4]])
    np.testing.assert_allclose(end.get_offsets(), [[3, 5]])


def test_batch_infers_bodyparts_per_file(tracks, tmp_path, capsys):
    (tmp_path / "other.csv").write_text("poll_x,poll_y,incomplete_x\n1,2,3\n2,3,4\n")
    out = tmp_path / "plots"
    plots.main(["--input-dir", str(tmp_path), "--bodyparts", "ALL",
                "--plot-trajectory", "--output-dir", str(out)])
    assert {p.name for p in out.iterdir()} == {
        "tracks_withers_xy_trajectory.png", "tracks_left_stifle_xy_trajectory.png",
        "other_poll_xy_trajectory.png",
    }
    assert "incomplete" in capsys.readouterr().err


def test_no_plots_reports_failure(tmp_path):
    args = ["--input-dir", str(tmp_path), "--bodyparts", "poll",
            "--output-dir", str(tmp_path / "plots")]
    with pytest.raises(SystemExit, match="No CSV files"):
        plots.main(args)
    (tmp_path / "other.csv").write_text("withers_x,withers_y\n1,2\n")
    with pytest.raises(SystemExit, match="No plots generated"):
        plots.main(args)


def test_batch_reports_read_failure_and_keeps_valid_results(tracks, tmp_path, capsys):
    (tmp_path / "empty.csv").write_text("withers_x,withers_y\n")
    out = tmp_path / "plots"
    with pytest.raises(SystemExit) as exc:
        plots.main(["--input-dir", str(tmp_path), "--bodyparts", "withers",
                    "--plot-trajectory", "--output-dir", str(out)])
    assert exc.value.code == 1
    assert "empty.csv" in capsys.readouterr().err
    assert (out / "tracks_withers_xy_trajectory.png").exists()
