import json
import logging
import pandas as pd
import pytest

from datetime import datetime, timezone
from unittest.mock import patch

from src.incremental_ingestion import main
from src.data_ingestion import transform_data


logger = logging.getLogger(__name__)


# Create synthetic GitHub PR records

def create_pr(number, state="closed"):

    return {
        "number": number,
        "title": f"Sample PR {number}",
        "state": state,

        "user": {
            "login": "developer_01",
            "type": "User"
        },

        "created_at": "2026-11-20T00:00:00Z",

        "updated_at": "2026-12-02T00:00:00Z",

        "closed_at": (
            "2026-12-02T00:00:00Z"
            if state == "closed"
            else None
        ),

        "merged_at": (
            "2026-12-02T00:00:00Z"
            if state == "closed"
            else None
        ),

        "author_association": "CONTRIBUTOR",

        "base": {"ref": "main"},

        "head": {"ref": f"feature-{number}"},

        "draft": False,

        "labels": []
    }

@pytest.fixture
def pipeline_environment(tmp_path):

    incremental_dir = tmp_path / "incremental"

    processed_dir = tmp_path / "processed"

    processed_dir.mkdir()

    paths = {

        "INCREMENTAL_DATA_DIR":
            incremental_dir,

        "PROCESSED_DATA_DIR":
            processed_dir,

        "PROCESSED_FILE_PATH":
            processed_dir / "processed.parquet",

        "INCREMENTAL_RAW_FILE_PATH":
            incremental_dir / "raw.json",

        "INCREMENTAL_QUARANTINE_FILE_PATH":
            incremental_dir / "quarantine.parquet",

        "INCREMENTAL_METADATA_FILE_PATH":
            incremental_dir / "metadata.json",

        "WATERMARK_FILE_PATH":
            incremental_dir / "watermark.json"
    }

    # Prepare existing operational dataset

    existing_records = [
        create_pr(101),
        create_pr(102)
    ]

    df_existing = transform_data(
        existing_records,
        logger
    )

    df_existing.to_parquet(
        paths["PROCESSED_FILE_PATH"],
        index=False
    )

    # Redirect production paths

    with patch.multiple(
        "src.incremental_ingestion",
        **paths,
        INITIAL_WATERMARK="2026-12-01T00:00:00+00:00",
        LOOKBACK_DAYS=3,
        GITHUB_TOKEN="test-token",
        START_DATE="2026-04-01"
    ):

        with patch(
            "src.incremental_ingestion.setup_logging",
            return_value=logger
        ):

            with patch(
                "src.incremental_ingestion.validate_config"
            ):

                yield paths, df_existing

def test_successful_incremental_pipeline(
    pipeline_environment
):

    paths, df_existing = pipeline_environment

    incoming_records = [
        create_pr(103, state="open")
    ]

    with patch(
        "src.incremental_ingestion.fetch_incremental_prs",
        return_value=incoming_records
    ):

        metadata = main(mode="incremental")

    df_result = pd.read_parquet(
        paths["PROCESSED_FILE_PATH"]
    )

    assert len(df_result) == 3

    assert df_result["pr_number"].is_unique

    assert metadata["new_records_inserted"] == 1

    assert metadata["total_consolidated_records"] == 3

    assert metadata["total_open_prs"] == 1

    assert paths["INCREMENTAL_RAW_FILE_PATH"].exists()

    assert paths["INCREMENTAL_QUARANTINE_FILE_PATH"].exists()

    assert paths["INCREMENTAL_METADATA_FILE_PATH"].exists()

    assert paths["WATERMARK_FILE_PATH"].exists()

    watermark = json.loads(
        paths["WATERMARK_FILE_PATH"].read_text(
            encoding="utf-8"
        )
    )

    assert watermark["last_successful_watermark"] == (
        metadata["candidate_watermark"]
    )

def test_incremental_pipeline_idempotency(
    pipeline_environment
):

    paths, df_existing = pipeline_environment

    incoming_records = [
        create_pr(103)
    ]

    with patch(
        "src.incremental_ingestion.fetch_incremental_prs",
        return_value=incoming_records
    ):

        first_metadata = main(mode="incremental")

        first_result = pd.read_parquet(
            paths["PROCESSED_FILE_PATH"]
        )

        second_metadata = main(mode="incremental")

        second_result = pd.read_parquet(
            paths["PROCESSED_FILE_PATH"]
        )

    pd.testing.assert_frame_equal(
        first_result,
        second_result
    )

    assert len(second_result) == 3

    assert first_metadata["new_records_inserted"] == 1

    assert second_metadata["new_records_inserted"] == 0

def test_incremental_pipeline_no_records(
    pipeline_environment
):

    paths, df_existing = pipeline_environment

    with patch(
        "src.incremental_ingestion.fetch_incremental_prs",
        return_value=[]
    ):

        metadata = main(mode="incremental")

    df_result = pd.read_parquet(
        paths["PROCESSED_FILE_PATH"]
    )

    pd.testing.assert_frame_equal(
        df_result,
        df_existing
    )

    assert metadata["total_raw_records"] == 0

    assert metadata["new_records_inserted"] == 0

    assert metadata["data_quality_percentage"] is None

    assert paths["WATERMARK_FILE_PATH"].exists()

def test_historical_reconciliation_pipeline(
    pipeline_environment
):

    paths, df_existing = pipeline_environment

    reconciliation_records = [
        create_pr(101),
        create_pr(102),
        create_pr(103, state="open")
    ]

    with patch(
        "src.incremental_ingestion.fetch_historical_prs",
        return_value=reconciliation_records
    ) as mock_fetch:

        metadata = main(mode="reconcile")

    df_result = pd.read_parquet(
        paths["PROCESSED_FILE_PATH"]
    )

    assert len(df_result) == 3

    assert metadata["load_type"] == "reconcile"

    assert metadata["new_records_inserted"] == 1

    assert metadata["total_open_prs"] == 1

    assert mock_fetch.call_args.kwargs["state"] == "all"

    assert paths["WATERMARK_FILE_PATH"].exists()

def test_incremental_storage_failure(
    pipeline_environment
):

    paths, df_existing = pipeline_environment

    incoming_records = [
        create_pr(103)
    ]

    with patch(
        "src.incremental_ingestion.fetch_incremental_prs",
        return_value=incoming_records
    ):

        with patch(
            "src.incremental_ingestion.save_incremental_data",
            side_effect=PermissionError(
                "Storage failure"
            )
        ):

            with pytest.raises(
                PermissionError,
                match="Storage failure"
            ):

                main(mode="incremental")

    assert not paths["WATERMARK_FILE_PATH"].exists()

    assert not paths["INCREMENTAL_METADATA_FILE_PATH"].exists()

    df_result = pd.read_parquet(
        paths["PROCESSED_FILE_PATH"]
    )

    pd.testing.assert_frame_equal(
        df_result,
        df_existing
    )

def test_incremental_metadata_failure(
    pipeline_environment
):

    paths, df_existing = pipeline_environment

    incoming_records = [
        create_pr(103)
    ]

    with patch(
        "src.incremental_ingestion.fetch_incremental_prs",
        return_value=incoming_records
    ):

        with patch(
            "src.incremental_ingestion.save_incremental_metadata",
            side_effect=PermissionError(
                "Metadata failure"
            )
        ):

            with pytest.raises(
                PermissionError,
                match="Metadata failure"
            ):

                main(mode="incremental")

    assert not paths["WATERMARK_FILE_PATH"].exists()

    df_result = pd.read_parquet(
        paths["PROCESSED_FILE_PATH"]
    )

    assert len(df_result) == 3

