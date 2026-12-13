"""Check the CSV contract between stages using a short, single-animal DLC track."""

import numpy as np
import pandas as pd
import pytest

from refinedlc import clean_coordinates, interpolate, likelihood_filter, position_filter


@pytest.mark.parametrize("batch", [False, True], ids=["file", "directory"])
def test_dlc_pipeline(tmp_path, batch):
    raw = tmp_path / "raw"
    raw.mkdir()
    name = "walk.csv"
    (raw / name).write_text(
        "scorer,DLC,DLC,DLC,DLC,DLC,DLC\n"
        "bodyparts,left_leg,left_leg,left_leg,poll,poll,poll\n"
        "coords,x,y,likelihood,x,y,likelihood\n"
        "0000,1,10,0.95,11,1,0.95\n"
        "0001,9,90,0.70,12,2,0.95\n"
        "0002,3,30,0.95,13,3,0.95\n"
        "0003,4,40,0.95,14,4,0.95\n"
        "0004,5,50,0.40,15,5,0.95\n"
        "0005,6,60,0.40,16,6,0.95\n"
        "0006,7,70,0.95,17,7,0.95\n"
        "0007,8,80,0.95,80,8,0.95\n"
    )

    def run(stage, source, target, *args):
        src, dst = tmp_path / source, tmp_path / target
        if batch:
            paths = ["--input-dir", str(src), "--output-dir", str(dst)]
        else:
            paths = ["--input", str(src / name), "--output", str(dst / name)]
        stage.main([*paths, *args])

    summary = tmp_path / "reports" / "likelihood.csv"
    run(clean_coordinates, "raw", "clean")
    run(likelihood_filter, "clean", "likelihood", "--threshold", "0.6",
        "--threshold-per", "left_leg=0.80", "--summary-csv", str(summary))
    run(position_filter, "likelihood", "position", "--threshold", "15")
    run(interpolate, "position", "result", "--method", "linear", "--max-gap", "1")

    result = pd.read_csv(tmp_path / "result" / name, dtype={"frame": str})
    assert result.frame.tolist() == [f"{n:04d}" for n in range(8)]
    # One short low-confidence gap is filled, the longer gap is untouched.
    np.testing.assert_allclose(result.left_leg_x, [1, 2, 3, 4, np.nan, np.nan, 7, 8])
    np.testing.assert_allclose(result.left_leg_y, -10 * result.left_leg_x)
    assert result.left_leg_likelihood.tolist() == [0.95, 0.7, 0.95, 0.95, 0.4, 0.4, 0.95, 0.95]
    assert pd.read_csv(summary).left_leg.tolist() == [37.5]
    # The fixed position filter rejects a final jump. No extrapolation follows.
    np.testing.assert_allclose(result.poll_x, [11, 12, 13, 14, 15, 16, 17, np.nan])
    np.testing.assert_allclose(result.poll_y, [-1, -2, -3, -4, -5, -6, -7, np.nan])
