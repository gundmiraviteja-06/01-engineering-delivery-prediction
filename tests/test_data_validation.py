import logging
import pandas as pd
import pytest

from src.config import (
    SNAPSHOT_PROCESSED_FILE_PATH as PROCESSED_FILE_PATH
)

from src.data_ingestion import (
    validate_data,
    quarantine_invalid_records
)


logger = logging.getLogger(__name__)


# --------------------------------------------------
# Test 1: Validate existing historical dataset
# --------------------------------------------------

@pytest.mark.skipif(
    not PROCESSED_FILE_PATH.exists(),
    reason="Historical Parquet file is unavailable"
)
# Test historical data quarantine and validation

@pytest.mark.skipif(
    not PROCESSED_FILE_PATH.exists(),
    reason="Historical Parquet file is unavailable"
)
def test_historical_data_validation():

    # Load existing historical dataset

    df = pd.read_parquet(PROCESSED_FILE_PATH)

    # Separate valid and invalid records

    df_valid, df_quarantine = quarantine_invalid_records(
        df,
        logger
    )

    # Validate record counts

    assert len(df) == 10648

    assert len(df_valid) == 10647

    assert len(df_quarantine) == 1

    # Verify that no records are lost

    assert len(df) == (
        len(df_valid) + len(df_quarantine)
    )

    # Verify the rejected PR number

    assert df_quarantine.loc[0, "pr_number"] == 76202

    # Verify rejection reasons

    assert df_quarantine.loc[0, "rejection_reason"] == (
        "Closed before creation; "
        "Merged before creation; "
        "Updated before creation"
    )

    # Validate accepted dataset

    result = validate_data(
        df_valid,
        logger
    )

    assert result is True

@pytest.fixture
def valid_dataset():

    return pd.DataFrame({

        "pr_number": [101, 102],

        "title": ["Fix scheduler", "Update documentation"],

        "state": ["closed", "closed"],

        "author": ["developer_01", "developer_02"],

        "author_type": ["User", "User"],

        "created_at": pd.to_datetime(
            ["2026-08-01", "2026-08-02"],
            utc=True
        ),

        "updated_at": pd.to_datetime(
            ["2026-08-03", "2026-08-04"],
            utc=True
        ),

        "closed_at": pd.to_datetime(
            ["2026-08-03", "2026-08-04"],
            utc=True
        ),

        "merged_at": pd.to_datetime(
            ["2026-08-03", None],
            utc=True
        ),

        "author_association": [
            "CONTRIBUTOR",
            "CONTRIBUTOR"
        ],

        "base_branch": ["main", "main"],

        "head_branch": ["fix-scheduler", "update-docs"],

        "draft": [False, False],

        "labels": ["[]", "[]"]
    })

# Test 1: Valid dataset

def test_valid_dataset(valid_dataset):

    assert validate_data(valid_dataset, logger) is True


# Test 2: Empty dataset

def test_empty_processed_dataset():

    with pytest.raises(
        ValueError,
        match="Processed dataset is empty"
    ):

        validate_data(pd.DataFrame(), logger)


# Test 3: Missing required columns

def test_missing_validation_columns(valid_dataset):

    df = valid_dataset.drop(columns=["created_at"])

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):

        validate_data(df, logger)


# Test 4: Missing mandatory values

def test_missing_mandatory_values(valid_dataset):

    valid_dataset.loc[0, "created_at"] = pd.NaT

    with pytest.raises(
        ValueError,
        match="Mandatory column created_at"
    ):

        validate_data(valid_dataset, logger)


# Test 5: Duplicate PR numbers

def test_duplicate_pr_numbers(valid_dataset):

    valid_dataset.loc[1, "pr_number"] = 101

    with pytest.raises(
        ValueError,
        match="Duplicate PR records found"
    ):

        validate_data(valid_dataset, logger)


# Test 6: Invalid PR state

def test_invalid_pr_state(valid_dataset):

    valid_dataset.loc[0, "state"] = "open"

    with pytest.raises(
        ValueError,
        match="Invalid PR states found"
    ):

        validate_data(valid_dataset, logger)


# Test 7: Closed before creation

def test_closed_before_creation(valid_dataset):

    valid_dataset.loc[0, "closed_at"] = pd.Timestamp(
        "2026-07-31",
        tz="UTC"
    )

    with pytest.raises(
        ValueError,
        match="PRs closed before creation"
    ):

        validate_data(valid_dataset, logger)


# Test 8: Merged before creation

def test_merged_before_creation(valid_dataset):

    valid_dataset.loc[0, "merged_at"] = pd.Timestamp(
        "2026-07-31",
        tz="UTC"
    )

    with pytest.raises(
        ValueError,
        match="PRs merged before creation"
    ):

        validate_data(valid_dataset, logger)


# Test 9: Updated before creation

def test_updated_before_creation(valid_dataset):

    valid_dataset.loc[0, "updated_at"] = pd.Timestamp(
        "2026-07-31",
        tz="UTC"
    )

    with pytest.raises(
        ValueError,
        match="PRs updated before creation"
    ):

        validate_data(valid_dataset, logger)


# Test 10: Outside extraction date range

def test_outside_date_range(valid_dataset):

    valid_dataset.loc[0, "created_at"] = pd.Timestamp(
        "2026-03-31",
        tz="UTC"
    )

    with pytest.raises(
        ValueError,
        match="PRs outside extraction date range"
    ):

        validate_data(valid_dataset, logger)


# Test 11: Missing merge timestamp is acceptable

def test_unmerged_pr_is_valid(valid_dataset):

    valid_dataset["merged_at"] = pd.to_datetime(
        [None] * len(valid_dataset),
        utc=True
    )

    assert validate_data(valid_dataset, logger) is True