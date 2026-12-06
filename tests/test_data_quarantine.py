import logging
import pandas as pd
import pytest

from unittest.mock import patch

from src.data_ingestion import quarantine_invalid_records


logger = logging.getLogger(__name__)


@pytest.fixture
def sample_dataset():

    total_records = 100

    df = pd.DataFrame({
        "pr_number": range(1, total_records + 1),

        "created_at": pd.Timestamp(
            "2026-08-01", tz="UTC"
        ),

        "closed_at": pd.Timestamp(
            "2026-08-02", tz="UTC"
        ),

        "merged_at": pd.Timestamp(
            "2026-08-02", tz="UTC"
        ),

        "updated_at": pd.Timestamp(
            "2026-08-02", tz="UTC"
        )
    })

    return df

# Test 1: No invalid records

def test_no_invalid_records(sample_dataset):

    df_valid, df_quarantine = quarantine_invalid_records(
        sample_dataset,
        logger
    )

    assert len(df_valid) == 100

    assert df_quarantine.empty


# Test 2: Invalid percentage equals threshold

def test_threshold_boundary(sample_dataset):

    sample_dataset.loc[0, "closed_at"] = pd.Timestamp(
        "2026-07-31", tz="UTC"
    )

    with patch(
        "src.data_ingestion.MAX_INVALID_RECORD_PERCENTAGE",
        1.0
    ):

        df_valid, df_quarantine = quarantine_invalid_records(
            sample_dataset,
            logger
        )

    assert len(df_valid) == 99

    assert len(df_quarantine) == 1

    assert df_quarantine.loc[0, "pr_number"] == 1

    assert df_quarantine.loc[0, "rejection_reason"] == (
        "Closed before creation"
    )

    assert len(df_valid) + len(df_quarantine) == 100


# Test 3: Invalid percentage exceeds threshold

def test_threshold_exceeded(sample_dataset):

    sample_dataset.loc[[0, 1], "closed_at"] = pd.Timestamp(
        "2026-07-31", tz="UTC"
    )

    with patch(
        "src.data_ingestion.MAX_INVALID_RECORD_PERCENTAGE",
        1.0
    ):

        with pytest.raises(
            ValueError,
            match="Data quality threshold exceeded"
        ):

            quarantine_invalid_records(
                sample_dataset,
                logger
            )


# Test 4: All records are invalid

def test_all_records_invalid(sample_dataset):

    sample_dataset["closed_at"] = pd.Timestamp(
        "2026-07-31", tz="UTC"
    )

    with patch(
        "src.data_ingestion.MAX_INVALID_RECORD_PERCENTAGE",
        100.0
    ):

        with pytest.raises(
            ValueError,
            match="no valid records remain"
        ):

            quarantine_invalid_records(
                sample_dataset,
                logger
            )


# Test 5: Empty dataset

def test_empty_quarantine_dataset():

    with pytest.raises(
        ValueError,
        match="Cannot screen an empty dataset"
    ):

        quarantine_invalid_records(
            pd.DataFrame(),
            logger
        )


# Test 6: Missing required columns

def test_missing_quarantine_columns(sample_dataset):

    sample_dataset = sample_dataset.drop(
        columns=["created_at"]
    )

    with pytest.raises(
        ValueError,
        match="Missing quarantine columns"
    ):

        quarantine_invalid_records(
            sample_dataset,
            logger
        )