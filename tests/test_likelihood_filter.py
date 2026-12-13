import pandas as pd
import pytest
from pathlib import Path
from refinedlc.likelihood_filter import likelihood_filter, main

def test_likelihood_filter(tmp_path: Path):
    # Create sample data with one likelihood column and corresponding coordinate columns.
    df = pd.DataFrame({
        "body_likelihood": [0.8, 0.5, 0.7],
        "body_x": [10, 15, 30],
        "body_y": [20, 25, 40]
    })
    
    # Write the sample data to a temporary CSV file.
    input_file = tmp_path / "input.csv"
    df.to_csv(input_file, index=False)
    
    # Define the output CSV file.
    output_file = tmp_path / "output.csv"
    
    # Set the likelihood threshold.
    threshold = 0.6

    # Execute the likelihood_filter function.
    likelihood_filter(str(input_file), str(output_file), threshold)

    # Read the resulting CSV.
    result_df = pd.read_csv(output_file)

    # Expected result:
    # Mask coordinates below the threshold and preserve the original likelihood.
    expected_df = pd.DataFrame({
        "body_likelihood": [0.8, 0.5, 0.7],
        "body_x": [10, None, 30],
        "body_y": [20, None, 40]
    })
    
    pd.testing.assert_frame_equal(result_df, expected_df, check_dtype=False)

def test_no_likelihood_columns(tmp_path: Path):
    # Create sample data without any likelihood columns.
    df = pd.DataFrame({
        "body_x": [10, 15, 30],
        "body_y": [20, 25, 40]
    })
    
    # Write the sample data to a temporary CSV file.
    input_file = tmp_path / "input_no_likelihood.csv"
    df.to_csv(input_file, index=False)
    
    # Define the output CSV file.
    output_file = tmp_path / "output_no_likelihood.csv"
    
    # Use any threshold since there are no likelihood columns.
    threshold = 0.6

    # Execute the likelihood_filter function.
    likelihood_filter(str(input_file), str(output_file), threshold)

    # Read the output data.
    result_df = pd.read_csv(output_file)
    
    # The data should remain unchanged.
    pd.testing.assert_frame_equal(result_df, df, check_dtype=False)


@pytest.fixture
def landmarks():
    return pd.DataFrame({
        f"{name}_{suffix}": values
        for name in ("left_knee", "withers", "poll")
        for suffix, values in (("x", [1, 2, 3]), ("y", [4, 5, 6]),
                               ("likelihood", [0.2, 0.6, 0.9]))
    })


def test_thresholds_without_global_default(tmp_path, landmarks):
    source, output = tmp_path / "in.csv", tmp_path / "out.csv"
    summary = tmp_path / "summary.csv"
    landmarks.to_csv(source, index=False)
    main(["--input", str(source), "--output", str(output), "--summary-csv", str(summary),
          "--threshold-per", "left_knee=0.9", "--threshold-per", "withers=0.6"])

    # Ties, likelihoods and the unlisted bodypart must all be preserved.
    expected = landmarks.copy()
    expected.loc[:1, ["left_knee_x", "left_knee_y"]] = pd.NA
    expected.loc[0, ["withers_x", "withers_y"]] = pd.NA
    pd.testing.assert_frame_equal(pd.read_csv(output), expected)
    row = pd.read_csv(summary, index_col="file").loc["in.csv"]
    assert row.to_dict() == pytest.approx({"left_knee": 200 / 3, "withers": 100 / 3})


def test_batch_percentiles_override_threshold_per_file(tmp_path, landmarks):
    source, output = tmp_path / "input", tmp_path / "output"
    summary = tmp_path / "summary.csv"
    source.mkdir()
    landmarks.to_csv(source / "a.csv", index=False)
    landmarks["left_knee_likelihood"] = [0.7, 0.8, 0.9]
    landmarks.to_csv(source / "b.csv", index=False)
    main(["--input-dir", str(source), "--output-dir", str(output),
          "--threshold", "0.85", "--percentile-per", "left_knee=50",
          "--percentile-per", "withers=0", "--summary-csv", str(summary)])

    rows = pd.read_csv(summary, index_col="file")
    for file, median in [("a.csv", 0.6), ("b.csv", 0.8)]:
        result = pd.read_csv(output / file)
        assert result.left_knee_x.isna().tolist() == [True, False, False]
        assert result.withers_y.notna().all()
        assert result.poll_y.isna().tolist() == [True, True, False]
        assert rows.loc[file].to_dict() == pytest.approx(
            {"left_knee": median, "withers": 0.2, "poll": 200 / 3})


def test_fixed_override_wins_over_both_percentiles(tmp_path, landmarks, caplog):
    source, output = tmp_path / "in.csv", tmp_path / "out.csv"
    landmarks.to_csv(source, index=False)
    main(["--input", str(source), "--output", str(output), "--percentile", "50",
          "--threshold-per", "left_knee=0", "--percentile-per", "left_knee=100",
          "--threshold-per", "poll=1"])
    result = pd.read_csv(output)
    assert result.left_knee_x.notna().all()
    assert result.withers_x.isna().tolist() == [True, False, False]
    assert result.poll_x.isna().all()
    assert "left_knee" in caplog.text and "--threshold-per" in caplog.text


def test_percentile_only_warns_on_unknown_bodypart(tmp_path, landmarks, caplog):
    source, output = tmp_path / "in.csv", tmp_path / "out.csv"
    landmarks.to_csv(source, index=False)
    main(["--input", str(source), "--output", str(output),
          "--percentile-per", "poll=100", "--percentile-per", "missing=50"])
    assert "missing" in caplog.text
    expected = landmarks.copy()
    expected.loc[:1, ["poll_x", "poll_y"]] = pd.NA
    pd.testing.assert_frame_equal(pd.read_csv(output), expected)


@pytest.mark.parametrize("options", [
    [], ["--threshold", "0.7", "--percentile", "10"],
    ["--threshold-per", "poll"], ["--threshold-per", "=0.7"],
    ["--threshold-per", "poll=1.1"], ["--threshold-per", "poll=nan"],
    ["--percentile-per", "poll=-1"], ["--percentile-per", "poll=101"],
    ["--percentile-per", "poll=invalid"],
])
def test_invalid_filter_arguments(options, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input", "in.csv", "--output", "out.csv", *options])
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize("batch", [True, False])
@pytest.mark.parametrize("collision", ["input", "output"])
def test_summary_cannot_overwrite_csv(tmp_path, landmarks, batch, collision):
    source = tmp_path / "in" / "sample.csv"
    target = tmp_path / "out" / "sample.csv"
    source.parent.mkdir()
    landmarks.to_csv(source, index=False)
    args = (["--input-dir", str(source.parent), "--output-dir", str(target.parent)] if batch
            else ["--input", str(source), "--output", str(target)])
    summary = source if collision == "input" else target
    with pytest.raises(SystemExit) as error:
        main([*args, "--threshold", "0.6", "--summary-csv", str(summary)])
    assert error.value.code == 2
    assert not target.exists()
    pd.testing.assert_frame_equal(pd.read_csv(source), landmarks)
