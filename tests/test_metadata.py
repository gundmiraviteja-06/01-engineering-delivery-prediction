import json
import logging
import pandas as pd
import pytest

from datetime import datetime, timezone
from unittest.mock import patch

from src.data_ingestion import save_metadata


logger = logging.getLogger(__name__)


@pytest.fixture
def metadata_test_data(tmp_path):

    all_records = [
        {"number": 101},
        {"number": 102},
        {"number": 103},
        {"number": 103}
    ]

    df_transformed = pd.DataFrame({
        "pr_number": [101, 102, 103],
        "merged_at": pd.to_datetime(
            ["2026-08-01", None, "2026-07-31"],
            utc=True
        )
    })

    df_valid = df_transformed.iloc[:2].copy()

    df_quarantine = df_transformed.iloc[2:].copy()

    paths = {
        "RAW_FILE_PATH":
            tmp_path / "raw.json",

        "PROCESSED_FILE_PATH":
            tmp_path / "processed.parquet",

        "QUARANTINE_FILE_PATH":
            tmp_path / "quarantine.parquet",

        "METADATA_FILE_PATH":
            tmp_path / "metadata.json"
    }

    # Create sample files for file-size calculation

    paths["RAW_FILE_PATH"].write_text(
        json.dumps(all_records),
        encoding="utf-8"
    )

    df_valid.to_parquet(
        paths["PROCESSED_FILE_PATH"],
        index=False
    )

    df_quarantine.to_parquet(
        paths["QUARANTINE_FILE_PATH"],
        index=False
    )

    return (
        all_records,
        df_transformed,
        df_valid,
        df_quarantine,
        paths
    )

# Test 1: Metadata creation and accuracy

def test_save_metadata(metadata_test_data):

    (
        all_records,
        df_transformed,
        df_valid,
        df_quarantine,
        paths
    ) = metadata_test_data

    start_time = datetime.now(timezone.utc)

    with patch.multiple(
        "src.data_ingestion",
        **paths,
        MAX_INVALID_RECORD_PERCENTAGE=40.0
    ):

        metadata = save_metadata(
            all_records,
            df_transformed,
            df_valid,
            df_quarantine,
            start_time,
            logger
        )

    # Verify record counts

    assert metadata["total_raw_records"] == 4

    assert metadata["total_transformed_records"] == 3

    assert metadata["duplicates_removed"] == 1

    assert metadata["total_valid_records"] == 2

    assert metadata["total_quarantined_records"] == 1

    assert metadata["total_merged_records"] == 1

    assert metadata["total_unmerged_records"] == 1

    # Verify quality percentages

    assert metadata["invalid_record_percentage"] == (
        pytest.approx(33.3333)
    )

    assert metadata["data_quality_percentage"] == (
        pytest.approx(66.6667)
    )

    assert metadata["quality_threshold_percentage"] == 40.0

    # Verify execution information

    assert metadata["execution_duration_seconds"] >= 0

    assert metadata["status"] == "success"

    assert metadata["load_type"] == "full"

    # Verify file sizes

    assert metadata["raw_file_size_bytes"] == (
        paths["RAW_FILE_PATH"].stat().st_size
    )

    assert metadata["processed_file_size_bytes"] == (
        paths["PROCESSED_FILE_PATH"].stat().st_size
    )

    assert metadata["quarantine_file_size_bytes"] == (
        paths["QUARANTINE_FILE_PATH"].stat().st_size
    )

    # Verify JSON file contents

    assert paths["METADATA_FILE_PATH"].exists()

    with open(
        paths["METADATA_FILE_PATH"],
        "r",
        encoding="utf-8"
    ) as file:

        loaded_metadata = json.load(file)

    assert loaded_metadata == metadata


# Test 2: Missing source file

def test_metadata_missing_file(metadata_test_data):

    (
        all_records,
        df_transformed,
        df_valid,
        df_quarantine,
        paths
    ) = metadata_test_data

    paths["RAW_FILE_PATH"].unlink()

    with patch.multiple(
        "src.data_ingestion",
        **paths
    ):

        with pytest.raises(FileNotFoundError):

            save_metadata(
                all_records,
                df_transformed,
                df_valid,
                df_quarantine,
                datetime.now(timezone.utc),
                logger
            )

    assert not paths["METADATA_FILE_PATH"].exists()


# Test 3: Metadata writing failure

def test_metadata_write_failure(metadata_test_data):

    (
        all_records,
        df_transformed,
        df_valid,
        df_quarantine,
        paths
    ) = metadata_test_data

    with patch.multiple(
        "src.data_ingestion",
        **paths
    ):

        with patch(
            "src.data_ingestion.write_json_atomic",
            side_effect=PermissionError(
                "Metadata write denied"
            )
        ):

            with pytest.raises(
                PermissionError,
                match="Metadata write denied"
            ):

                save_metadata(
                    all_records,
                    df_transformed,
                    df_valid,
                    df_quarantine,
                    datetime.now(timezone.utc),
                    logger
                )

    assert not paths["METADATA_FILE_PATH"].exists()