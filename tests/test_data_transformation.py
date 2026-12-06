import json
import logging
import pandas as pd
import pytest

from src.config import (
    SNAPSHOT_RAW_FILE_PATH as RAW_FILE_PATH,
    SNAPSHOT_PROCESSED_FILE_PATH as PROCESSED_FILE_PATH
)

from src.data_ingestion import transform_data


logger = logging.getLogger(__name__)

# Reusable sample PR dataset

@pytest.fixture
def sample_pr_records():

    return [
        {
            "number": 101,
            "title": "Fix scheduler issue",
            "state": "closed",
            "user": {
                "login": "developer_01",
                "type": "User"
            },
            "created_at": "2026-08-01T10:00:00Z",
            "updated_at": "2026-08-02T10:00:00Z",
            "closed_at": "2026-08-02T10:00:00Z",
            "merged_at": "2026-08-02T10:00:00Z",
            "author_association": "CONTRIBUTOR",
            "base": {
                "ref": "main"
            },
            "head": {
                "ref": "fix-scheduler"
            },
            "draft": False,
            "labels": [
                {"name": "bug"}
            ]
        }
    ]

# Test nested JSON transformation

def test_nested_json_transformation(sample_pr_records):

    df = transform_data(
        sample_pr_records,
        logger
    )

    assert df.shape == (1, 14)

    assert df.loc[0, "pr_number"] == 101

    assert df.loc[0, "author"] == "developer_01"

    assert df.loc[0, "author_type"] == "User"

    assert df.loc[0, "base_branch"] == "main"

    assert df.loc[0, "head_branch"] == "fix-scheduler"


# Test transformation using existing historical data

@pytest.mark.skipif(
    not RAW_FILE_PATH.exists()
    or not PROCESSED_FILE_PATH.exists(),
    reason="Historical data files are unavailable"
)
def test_historical_data_transformation():

    # Load existing raw JSON data

    with open(
        RAW_FILE_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        all_records = json.load(file)

    # Execute our newly developed function

    df_transformed = transform_data(
        all_records,
        logger
    )

    # Load existing Parquet dataset

    df_existing = pd.read_parquet(
        PROCESSED_FILE_PATH
    )

    df_existing = df_existing.reset_index(
        drop=True
    )

    # Validate record counts

    assert len(all_records) == 10649

    assert df_transformed.shape == (10648, 14)

    # Validate duplicates

    assert df_transformed["pr_number"].duplicated().sum() == 0

    # Compare both DataFrames

    pd.testing.assert_frame_equal(
        df_transformed,
        df_existing
    )

# Test duplicate PR records

def test_duplicate_records(sample_pr_records):

    duplicate_record = sample_pr_records[0].copy()

    duplicate_record["title"] = "Modified title"

    sample_pr_records.append(duplicate_record)

    df = transform_data(
        sample_pr_records,
        logger
    )

    assert len(df) == 1

    assert df["pr_number"].duplicated().sum() == 0

    assert df.loc[0, "title"] == "Fix scheduler issue"

# Test empty raw dataset

def test_empty_raw_dataset():

    with pytest.raises(
        ValueError,
        match="Raw dataset is empty"
    ):

        transform_data([], logger)


# Test missing mandatory columns

def test_missing_required_columns(sample_pr_records):

    del sample_pr_records[0]["created_at"]

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):

        transform_data(sample_pr_records, logger)


# Test invalid timestamp conversion

def test_invalid_timestamp(sample_pr_records):

    sample_pr_records[0]["created_at"] = "invalid_date"

    df = transform_data(sample_pr_records, logger)

    assert pd.isna(df.loc[0, "created_at"])


# Test nested labels serialization

def test_labels_serialization(sample_pr_records):

    df = transform_data(sample_pr_records, logger)

    labels = df.loc[0, "labels"]

    assert isinstance(labels, str)

    assert json.loads(labels) == [
        {"name": "bug"}
    ]