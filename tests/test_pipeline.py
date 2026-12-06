import logging
import pandas as pd
import pytest

from unittest.mock import MagicMock, patch, ANY

from src.data_ingestion import main


logger = logging.getLogger(__name__)


@pytest.fixture
def mocked_pipeline():

    # Prepare sample datasets

    all_records = [
        {"number": 101},
        {"number": 102}
    ]

    df_transformed = pd.DataFrame({
        "pr_number": [101, 102]
    })

    df_valid = df_transformed.copy()

    df_quarantine = df_transformed.iloc[0:0].copy()

    metadata = {
        "status": "success",
        "total_raw_records": 2,
        "total_valid_records": 2,
        "total_quarantined_records": 0
    }

    # Prepare mock functions

    mocks = {
        "setup_logging":
            MagicMock(return_value=logger),

        "validate_config":
            MagicMock(),

        "fetch_historical_prs":
            MagicMock(return_value=all_records),

        "transform_data":
            MagicMock(return_value=df_transformed),

        "quarantine_invalid_records":
            MagicMock(
                return_value=(df_valid, df_quarantine)
            ),

        "validate_data":
            MagicMock(return_value=True),

        "save_data":
            MagicMock(),

        "save_metadata":
            MagicMock(return_value=metadata)
    }

    # Track the execution order

    execution_tracker = MagicMock()

    for name, mock_function in mocks.items():

        execution_tracker.attach_mock(
            mock_function,
            name
        )

    # Replace actual functions temporarily

    with patch.multiple(
        "src.data_ingestion",
        **mocks
    ):

        yield mocks, execution_tracker, metadata

# Test 1: Successful pipeline execution

def test_successful_pipeline(mocked_pipeline):

    mocks, tracker, metadata = mocked_pipeline

    result = main()

    # Verify returned metadata

    assert result == metadata

    # Verify every function executed exactly once

    for mock_function in mocks.values():

        mock_function.assert_called_once()

    # Verify execution order

    actual_order = [
        item[0] for item in tracker.mock_calls
    ]

    expected_order = [
        "setup_logging",
        "validate_config",
        "fetch_historical_prs",
        "transform_data",
        "quarantine_invalid_records",
        "validate_data",
        "save_data",
        "save_metadata"
    ]

    assert actual_order == expected_order

    # Verify extraction arguments

    mocks["fetch_historical_prs"].assert_called_once_with(
        ANY,
        ANY,
        ANY,
        ANY,
        logger
    )

    # Verify transformed data reaches quarantine

    transformed_argument = (
        mocks["quarantine_invalid_records"]
        .call_args.args[0]
    )

    assert transformed_argument is (
        mocks["transform_data"].return_value
    )

    # Verify only accepted records reach validation

    valid_argument = (
        mocks["validate_data"].call_args.args[0]
    )

    assert valid_argument is (
        mocks["quarantine_invalid_records"]
        .return_value[0]
    )

# Test 2-5: Pipeline failure scenarios

@pytest.mark.parametrize(
    "failing_stage, expected_exception, blocked_stages",
    [
        (
            "validate_config",
            ValueError("Invalid configuration"),
            [
                "fetch_historical_prs",
                "transform_data",
                "quarantine_invalid_records",
                "validate_data",
                "save_data",
                "save_metadata"
            ]
        ),

        (
            "fetch_historical_prs",
            ConnectionError("API connection failed"),
            [
                "transform_data",
                "quarantine_invalid_records",
                "validate_data",
                "save_data",
                "save_metadata"
            ]
        ),

        (
            "validate_data",
            ValueError("Data quality validation failed"),
            [
                "save_data",
                "save_metadata"
            ]
        ),

        (
            "save_data",
            PermissionError("Storage access denied"),
            [
                "save_metadata"
            ]
        )
    ]
)

def test_pipeline_failure(
    mocked_pipeline,
    failing_stage,
    expected_exception,
    blocked_stages
):

    mocks, tracker, metadata = mocked_pipeline

    # Simulate failure at the selected stage

    mocks[failing_stage].side_effect = (
        expected_exception
    )

    # Verify exception is propagated

    with pytest.raises(
        type(expected_exception),
        match=str(expected_exception)
    ):

        main()

    # Verify failing function was executed

    mocks[failing_stage].assert_called_once()

    # Verify subsequent stages were not executed

    for stage in blocked_stages:

        mocks[stage].assert_not_called()