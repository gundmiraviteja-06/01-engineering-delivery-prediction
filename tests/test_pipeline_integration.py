import json
import logging
import pandas as pd
import pytest

from unittest.mock import patch

from src.config import (
    SNAPSHOT_RAW_FILE_PATH as RAW_FILE_PATH
)
from src.data_ingestion import main


logger = logging.getLogger(__name__)

@pytest.mark.skipif(
    not RAW_FILE_PATH.exists(),
    reason="Historical raw JSON file is unavailable"
)
def test_historical_pipeline_integration(tmp_path):

    # Step 1: Load original historical raw data

    with open(
        RAW_FILE_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        all_records = json.load(file)

    # Step 2: Define temporary directories

    raw_dir = tmp_path / "raw"

    processed_dir = tmp_path / "processed"

    quarantine_dir = tmp_path / "quarantine"

    # Step 3: Define temporary configuration

    paths = {

        "RAW_DATA_DIR": raw_dir,

        "PROCESSED_DATA_DIR": processed_dir,

        "QUARANTINE_DATA_DIR": quarantine_dir,

        "RAW_FILE_PATH":
            raw_dir / "airflow_pull_requests_raw.json",

        "PROCESSED_FILE_PATH":
            processed_dir / "airflow_pull_requests.parquet",

        "QUARANTINE_FILE_PATH":
            quarantine_dir / "invalid_pull_requests.parquet",

        "METADATA_FILE_PATH":
            raw_dir / "extraction_metadata.json"
    }

    # Step 4: Redirect paths and mock external extraction

    with patch.multiple(
        "src.data_ingestion",
        **paths
    ):

        with patch(
            "src.data_ingestion.fetch_historical_prs",
            return_value=all_records
        ) as mock_fetch:

            with patch(
                "src.data_ingestion.setup_logging",
                return_value=logger
            ):

                with patch(
                    "src.data_ingestion.GITHUB_TOKEN",
                    "test-token"
                ):

                    # Execute the real pipeline

                    metadata = main()

    mock_fetch.assert_called_once()

    # Step 5: Verify metadata record counts

    assert metadata["status"] == "success"

    assert metadata["total_raw_records"] == 10649

    assert metadata["total_transformed_records"] == 10648

    assert metadata["duplicates_removed"] == 1

    assert metadata["total_valid_records"] == 10647

    assert metadata["total_quarantined_records"] == 1

    assert metadata["total_merged_records"] == 8229

    assert metadata["total_unmerged_records"] == 2418

    assert metadata["invalid_record_percentage"] == (
        pytest.approx(0.0094)
    )

    # Step 6: Verify all output files

    assert paths["RAW_FILE_PATH"].exists()

    assert paths["PROCESSED_FILE_PATH"].exists()

    assert paths["QUARANTINE_FILE_PATH"].exists()

    assert paths["METADATA_FILE_PATH"].exists()

    # Step 7: Read generated Parquet files

    df_valid = pd.read_parquet(
        paths["PROCESSED_FILE_PATH"]
    )

    df_quarantine = pd.read_parquet(
        paths["QUARANTINE_FILE_PATH"]
    )

    # Step 8: Validate stored datasets

    assert len(df_valid) == 10647

    assert len(df_quarantine) == 1

    assert df_valid["pr_number"].is_unique

    assert 76202 not in df_valid["pr_number"].values

    assert df_quarantine.loc[0, "pr_number"] == 76202

    # Step 9: Verify record count reconciliation

    assert len(all_records) == (

        metadata["duplicates_removed"]

        + len(df_valid)

        + len(df_quarantine)
    )

    # Step 10: Verify stored metadata

    with open(
        paths["METADATA_FILE_PATH"],
        "r",
        encoding="utf-8"
    ) as file:

        stored_metadata = json.load(file)

    assert stored_metadata == metadata

    print("\nHistorical pipeline integration successful")

    print("Raw records:", len(all_records))

    print("Accepted records:", len(df_valid))

    print("Quarantined records:", len(df_quarantine))

    print("Output directory:", tmp_path)