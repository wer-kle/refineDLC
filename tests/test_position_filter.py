import pandas as pd
import numpy as np
import pytest
from pathlib import Path
from refinedlc.position_filter import main, position_filter

def test_position_filter_euclidean(tmp_path: Path):
    """
    Test the 'euclidean' method:
    - For a body part 'part1' with coordinates:
        Row0: (10,20)
        Row1: (12,24)  -> Euclidean diff ≈ 4.47 (below threshold 5)
        Row2: (20,30)  -> Euclidean diff = 10 (above threshold 5)
    Expected result:
        Row0 and Row1 remain unchanged,
        Row2 has both coordinates set to NaN.
    """
    df = pd.DataFrame({
        "part1_x": [10, 12, 20],
        "part1_y": [20, 24, 30]
    })
    input_file = tmp_path / "input_euclidean.csv"
    df.to_csv(input_file, index=False)

    output_file = tmp_path / "output_euclidean.csv"
    threshold = 5.0
    method = "euclidean"

    position_filter(str(input_file), str(output_file), method, threshold)

    result_df = pd.read_csv(output_file)
    expected_df = pd.DataFrame({
        "part1_x": [10, 12, np.nan],
        "part1_y": [20, 24, np.nan]
    })
    pd.testing.assert_frame_equal(result_df, expected_df, check_dtype=False)

def test_position_filter_x(tmp_path: Path):
    """
    Test the 'x' method:
    - For a body part 'part1' with coordinates:
        Row0: (10,20)
        Row1: (16,21) -> x-diff = 6 (above threshold 5)
        Row2: (20,22) -> x-diff = 4 (below threshold)
    Expected result:
        Row0 and Row2 remain unchanged,
        Row1 has both coordinates set to NaN.
    """
    df = pd.DataFrame({
        "part1_x": [10, 16, 20],
        "part1_y": [20, 21, 22]
    })
    input_file = tmp_path / "input_x.csv"
    df.to_csv(input_file, index=False)

    output_file = tmp_path / "output_x.csv"
    threshold = 5.0
    method = "x"

    position_filter(str(input_file), str(output_file), method, threshold)

    result_df = pd.read_csv(output_file)
    expected_df = pd.DataFrame({
        "part1_x": [10, np.nan, 20],
        "part1_y": [20, np.nan, 22]
    })
    pd.testing.assert_frame_equal(result_df, expected_df, check_dtype=False)

def test_position_filter_y(tmp_path: Path):
    """
    Test the 'y' method:
    - For a body part 'part1' with coordinates:
        Row0: (10,20)
        Row1: (12,27) -> y-diff = 7 (above threshold 5)
        Row2: (15,35) -> y-diff = 8 (above threshold 5)
    Expected result:
        Row0 remains unchanged,
        Row1 and Row2 have both coordinates set to NaN.
    """
    df = pd.DataFrame({
        "part1_x": [10, 12, 15],
        "part1_y": [20, 27, 35]
    })
    input_file = tmp_path / "input_y.csv"
    df.to_csv(input_file, index=False)

    output_file = tmp_path / "output_y.csv"
    threshold = 5.0
    method = "y"

    position_filter(str(input_file), str(output_file), method, threshold)

    result_df = pd.read_csv(output_file)
    expected_df = pd.DataFrame({
        "part1_x": [10, np.nan, np.nan],
        "part1_y": [20, np.nan, np.nan]
    })
    pd.testing.assert_frame_equal(result_df, expected_df, check_dtype=False)


@pytest.mark.parametrize("mode", ["threshold", "mad", "iqr", "adj_iqr", "std", "percentile"])
def test_constant_motion_preserves_first_frame(tmp_path, mode):
    original = pd.DataFrame({"leg_x": range(15), "leg_y": 1, "leg_likelihood": 0.8})
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    original.to_csv(source, index=False)
    position_filter(source, target, mode=mode, threshold=1, percentile=50, log_transform=True)
    pd.testing.assert_frame_equal(pd.read_csv(target), original, check_dtype=False)


@pytest.mark.parametrize("xs", [[], [1], [1, np.nan, 5], [np.nan, np.nan]])
def test_no_measurable_displacement(tmp_path, xs):
    original = pd.DataFrame({"leg_x": xs, "leg_y": xs})
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    original.to_csv(source, index=False)
    position_filter(source, target, mode="mad")
    pd.testing.assert_frame_equal(pd.read_csv(target), pd.read_csv(source))


def test_percentile_uses_measured_displacements_only(tmp_path):
    # Displacements of 4, 5 and 10 give a median of 5. Including zero would
    # lower this to 4.5 and incorrectly mask the third observation.
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    df = pd.DataFrame({"leg_x": [0, 4, 9, 19], "leg_y": 2, "leg_likelihood": 0.9})
    df.to_csv(source, index=False)
    position_filter(source, target, mode="percentile", percentile=50)
    df.loc[3, ["leg_x", "leg_y"]] = np.nan
    pd.testing.assert_frame_equal(pd.read_csv(target), df)


@pytest.mark.parametrize("mode", ["mad", "iqr", "adj_iqr", "std"])
def test_robust_cutoffs_reject_a_large_jump(tmp_path, mode):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    df = pd.DataFrame({"leg_x": [*range(20), 100, 101], "leg_y": 2})
    df.to_csv(source, index=False)
    position_filter(source, target, mode=mode)
    df.loc[20] = np.nan
    pd.testing.assert_frame_equal(pd.read_csv(target), df, check_dtype=False)


@pytest.mark.parametrize("options", [
    ["--threshold", "-1"], ["--percentile", "101"],
    ["--stat-method", "iqr", "--iqr-multiplier", "nan"],
    ["--stat-method", "mad", "--mad-threshold", "inf"],
])
def test_invalid_cli_cutoffs(tmp_path, options):
    with pytest.raises(SystemExit) as error:
        main(["--input", "in.csv", "--output", str(tmp_path / "out.csv"), *options])
    assert error.value.code == 2


def test_adjusted_iqr_with_only_one_observed_step(tmp_path):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    df = pd.DataFrame({"leg_x": [1, 2, np.nan, 6], "leg_y": 3})
    df.to_csv(source, index=False)
    position_filter(source, target, mode="adj_iqr")
    pd.testing.assert_frame_equal(pd.read_csv(target), df)
