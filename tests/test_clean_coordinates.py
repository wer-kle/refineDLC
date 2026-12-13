import pandas as pd
import pytest
from pathlib import Path
from refinedlc.clean_coordinates import clean_coordinates, main


def test_clean_coordinates(tmp_path: Path):
    # Create sample input data with coordinate columns.
    # Row 1 is all zeros and should be removed.
    sample_data = pd.DataFrame({
        "handler_leg1_x": [10, 0, 5],
        "handler_leg1_y": [20, 0, 15],
        "body_x": [5, 0, 3],
        "body_y": [25, 0, 20]
    })

    # Write the sample data to a temporary input CSV file.
    input_csv = tmp_path / "input.csv"
    sample_data.to_csv(input_csv, index=False)

    # Define the output CSV file path.
    output_csv = tmp_path / "output.csv"

    # Specify body parts to exclude.
    exclude_parts = "handler_leg1"

    # Execute the cleaning function.
    clean_coordinates(str(input_csv), str(output_csv), exclude_parts)

    # Read the cleaned output.
    cleaned_data = pd.read_csv(output_csv)

    # Check that the row with all zeros (row index 1) has been removed.
    # Original data had 3 rows; we expect 2 rows after cleaning.
    assert len(cleaned_data) == 2

    # Verify that columns starting with 'handler_leg1' have been dropped.
    assert "handler_leg1_x" not in cleaned_data.columns
    assert "handler_leg1_y" not in cleaned_data.columns

    # The remaining columns should be 'body_x' and 'body_y'.
    expected_columns = {"body_x", "body_y"}
    assert set(cleaned_data.columns) == expected_columns

    # Inversion changes the sign and keeps the original coordinate origin.
    assert cleaned_data["body_x"].tolist() == [5, 3]
    assert cleaned_data["body_y"].tolist() == [-25, -20]


def test_dlc_header_and_frame_ids(tmp_path):
    source, output = tmp_path / "raw.csv", tmp_path / "nested" / "cleaned.csv"
    source.write_text(
        "scorer,DLC,DLC,DLC\n"
        "bodyparts,left_knee,left_knee,left_knee\n"
        "coords,x,y,likelihood\n"
        "0007,3,4,0.8\n"
        "0008,0,0,0.99\n"
        "0009,0,,0.02\n"
    )
    clean_coordinates(source, output)
    result = pd.read_csv(output, dtype={"frame": str})
    assert list(result) == ["frame", "left_knee_x", "left_knee_y", "left_knee_likelihood"]
    assert result.frame.tolist() == ["0007", "0009"]
    assert result.left_knee_y.iloc[0] == -4
    assert pd.isna(result.left_knee_y.iloc[1])
    assert result.left_knee_likelihood.tolist() == [0.8, 0.02]


def test_batch_keeps_y_and_excludes_only_exact_bodypart(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "out"
    source.mkdir()
    (source / "flat.csv").write_text(
        "frame,leg_x,leg_y,leg_likelihood,leg_tip_x,leg_tip_y,leg_note\n"
        "3,1,2,0.9,0,0,tracked\n"
    )
    (source / "dlc.csv").write_text(
        "DLC,DLC,DLC\nleg_tip,leg_tip,leg_tip\nx,y,likelihood\n2,4,0.8\n"
    )
    main(["--input-dir", str(source), "--output-dir", str(output),
          "--exclude", "leg", "--no-invert-y"])
    # The full frame was not all zero before exclusions.
    assert pd.read_csv(output / "flat.csv").to_dict("list") == {
        "frame": [3], "leg_tip_x": [0], "leg_tip_y": [0], "leg_note": ["tracked"]}
    assert pd.read_csv(output / "dlc.csv").leg_tip_y.tolist() == [4]


@pytest.mark.parametrize("header", [
    "scorer,A,A,B,B\nbodyparts,leg,leg,leg,leg\ncoords,x,y,x,y\n",
    "scorer,A,A\nindividuals,one,one\nbodyparts,leg,leg\ncoords,x,y\n",
])
def test_ambiguous_or_unsupported_header(tmp_path, header):
    source, output = tmp_path / "raw.csv", tmp_path / "out.csv"
    source.write_text(header)
    with pytest.raises(ValueError):
        clean_coordinates(source, output)
    assert not output.exists()


def test_empty_batch_is_an_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 2
    assert "No CSV files" in capsys.readouterr().err
