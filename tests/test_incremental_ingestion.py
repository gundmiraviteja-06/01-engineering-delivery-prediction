import json
import logging
import pytest
import pandas as pd
from datetime import datetime, timezone, timedelta
from unittest.mock import patch, MagicMock

from src.incremental_ingestion import (
    parse_watermark,
    load_watermark,
    get_extraction_window,
    save_watermark,
    fetch_incremental_prs,
    upsert_data
)

from src.data_ingestion import validate_data
logger = logging.getLogger(__name__)


@pytest.fixture
def temporary_watermark(tmp_path):

    watermark_path = tmp_path / "watermark.json"

    with patch.multiple(
        "src.incremental_ingestion",

        WATERMARK_FILE_PATH=watermark_path,

        INITIAL_WATERMARK="2026-12-01T00:00:00+00:00",

        LOOKBACK_DAYS=3
    ):

        yield watermark_path

# Test 1: Parse a valid watermark

def test_parse_valid_watermark():

    result = parse_watermark(
        "2026-12-01T05:30:00+05:30"
    )

    expected = datetime(
        2026, 12, 1,
        tzinfo=timezone.utc
    )

    assert result == expected

    assert result.tzinfo == timezone.utc


# Test 2: Reject timezone-naive watermark

def test_watermark_without_timezone():

    with pytest.raises(
        ValueError,
        match="Watermark must contain timezone information"
    ):

        parse_watermark("2026-12-01T00:00:00")


# Test 3: Initial watermark

def test_load_initial_watermark(temporary_watermark):

    assert not temporary_watermark.exists()

    result = load_watermark(logger)

    assert result == datetime(
        2026, 12, 1,
        tzinfo=timezone.utc
    )


# Test 4: Load existing watermark

def test_load_existing_watermark(temporary_watermark):

    watermark_data = {
        "last_successful_watermark":
            "2026-12-03T00:00:00+00:00",

        "status": "success"
    }

    temporary_watermark.write_text(
        json.dumps(watermark_data),
        encoding="utf-8"
    )

    result = load_watermark(logger)

    assert result == datetime(
        2026, 12, 3,
        tzinfo=timezone.utc
    )


# Test 5: Verify extraction window

def test_extraction_window(temporary_watermark):

    watermark = datetime(
        2026, 12, 1,
        tzinfo=timezone.utc
    )

    before_execution = datetime.now(timezone.utc)

    start_time, end_time = get_extraction_window(
        watermark,
        logger
    )

    after_execution = datetime.now(timezone.utc)

    assert start_time == datetime(
        2026, 11, 28,
        tzinfo=timezone.utc
    )

    assert before_execution <= end_time <= after_execution


# Test 6: Reject negative lookback

def test_negative_lookback(temporary_watermark):

    watermark = datetime.now(timezone.utc)

    with patch(
        "src.incremental_ingestion.LOOKBACK_DAYS",
        -1
    ):

        with pytest.raises(
            ValueError,
            match="Lookback days cannot be negative"
        ):

            get_extraction_window(watermark, logger)


# Test 7: Reject future extraction watermark

def test_future_extraction_watermark(temporary_watermark):

    future_watermark = (
        datetime.now(timezone.utc)
        + timedelta(days=1)
    )

    with pytest.raises(
        ValueError,
        match="Watermark cannot be in the future"
    ):

        get_extraction_window(
            future_watermark,
            logger
        )


# Test 8: Save watermark successfully

def test_save_watermark(temporary_watermark):

    new_watermark = datetime(
        2026, 12, 3,
        tzinfo=timezone.utc
    )

    result = save_watermark(
        new_watermark,
        logger
    )

    assert temporary_watermark.exists()

    stored_data = json.loads(
        temporary_watermark.read_text(
            encoding="utf-8"
        )
    )

    assert stored_data == result

    assert stored_data["status"] == "success"

    assert load_watermark(logger) == new_watermark


# Test 9: Prevent backward watermark movement

def test_backward_watermark(temporary_watermark):

    existing_watermark = datetime(
        2026, 12, 3,
        tzinfo=timezone.utc
    )

    save_watermark(existing_watermark, logger)

    older_watermark = datetime(
        2026, 12, 2,
        tzinfo=timezone.utc
    )

    with pytest.raises(
        ValueError,
        match="Watermark cannot move backwards"
    ):

        save_watermark(older_watermark, logger)

    assert load_watermark(logger) == existing_watermark


# Test 10: Prevent future watermark storage

def test_save_future_watermark(temporary_watermark):

    future_watermark = (
        datetime.now(timezone.utc)
        + timedelta(days=1)
    )

    with pytest.raises(
        ValueError,
        match="Watermark cannot be in the future"
    ):

        save_watermark(future_watermark, logger)

    assert not temporary_watermark.exists()

@pytest.fixture
def extraction_parameters():

    start_time = datetime(
        2026, 12, 1,
        tzinfo=timezone.utc
    )

    end_time = datetime(
        2026, 12, 6,
        tzinfo=timezone.utc
    )

    return (
        "https://example.com/pulls",
        {"Authorization": "Bearer test-token"},
        start_time,
        end_time,
        logger
    )

# Test 11: Pagination and date filtering

def test_incremental_pagination(extraction_parameters):

    page1 = MagicMock()

    page1.json.return_value = [
        {
            "number": 101,
            "created_at": "2026-12-05T00:00:00Z",
            "updated_at": "2026-12-06T00:00:00Z"
        },
        {
            "number": 102,
            "created_at": "2026-12-04T00:00:00Z",
            "updated_at": "2026-12-05T00:00:00Z"
        },
        {
            "number": 103,
            "created_at": "2026-11-15T00:00:00Z",
            "updated_at": "2026-12-03T00:00:00Z"
        }
    ]

    page1.links = {"next": {}}

    page2 = MagicMock()

    page2.json.return_value = [
        {
            "number": 104,
            "created_at": "2026-03-01T00:00:00Z",
            "updated_at": "2026-12-02T00:00:00Z"
        },
        {
            "number": 105,
            "created_at": "2026-11-25T00:00:00Z",
            "updated_at": "2026-12-01T00:00:00Z"
        },
        {
            "number": 106,
            "created_at": "2026-11-20T00:00:00Z",
            "updated_at": "2026-11-30T00:00:00Z"
        }
    ]

    page2.links = {"next": {}}

    with patch(
        "src.incremental_ingestion.make_api_request",
        side_effect=[page1, page2]
    ) as mock_request:

        with patch(
            "src.incremental_ingestion.time.sleep"
        ):

            records = fetch_incremental_prs(
                *extraction_parameters
            )

    assert [record["number"] for record in records] == (
        [102, 103, 105]
    )

    assert mock_request.call_count == 2

    first_params = mock_request.call_args_list[0].args[2]

    assert first_params["state"] == "all"

    assert first_params["sort"] == "updated"

    assert first_params["direction"] == "desc"

    assert first_params["page"] == 1

    second_params = mock_request.call_args_list[1].args[2]

    assert second_params["page"] == 2


# Test 12: No next API page

def test_incremental_no_next_page(extraction_parameters):

    response = MagicMock()

    response.json.return_value = [
        {
            "number": 201,
            "created_at": "2026-11-20T00:00:00Z",
            "updated_at": "2026-12-04T00:00:00Z"
        }
    ]

    response.links = {}

    with patch(
        "src.incremental_ingestion.make_api_request",
        return_value=response
    ) as mock_request:

        records = fetch_incremental_prs(
            *extraction_parameters
        )

    assert len(records) == 1

    mock_request.assert_called_once()


# Test 13: Empty API response

def test_incremental_empty_response(extraction_parameters):

    response = MagicMock()

    response.json.return_value = []

    response.links = {}

    with patch(
        "src.incremental_ingestion.make_api_request",
        return_value=response
    ):

        records = fetch_incremental_prs(
            *extraction_parameters
        )

    assert records == []


# Test 14: No records within extraction window

def test_incremental_no_matching_records(
    extraction_parameters
):

    response = MagicMock()

    response.json.return_value = [
        {
            "number": 301,
            "created_at": "2026-11-10T00:00:00Z",
            "updated_at": "2026-11-25T00:00:00Z"
        }
    ]

    response.links = {"next": {}}

    with patch(
        "src.incremental_ingestion.make_api_request",
        return_value=response
    ) as mock_request:

        records = fetch_incremental_prs(
            *extraction_parameters
        )

    assert records == []

    mock_request.assert_called_once()


# Test 15: Invalid API response

def test_incremental_invalid_response(
    extraction_parameters
):

    response = MagicMock()

    response.json.return_value = {
        "message": "Unexpected response"
    }

    with patch(
        "src.incremental_ingestion.make_api_request",
        return_value=response
    ):

        with pytest.raises(
            ValueError,
            match="Unexpected API response format"
        ):

            fetch_incremental_prs(
                *extraction_parameters
            )


# Test 16: Invalid extraction window

def test_invalid_incremental_window(
    extraction_parameters
):

    api_url, headers, start, end, logger = (
        extraction_parameters
    )

    with patch(
        "src.incremental_ingestion.make_api_request"
    ) as mock_request:

        with pytest.raises(
            ValueError,
            match="Invalid incremental extraction window"
        ):

            fetch_incremental_prs(
                api_url,
                headers,
                end,
                start,
                logger
            )

    mock_request.assert_not_called()

# --------------------------------------------------
# Synthetic dataset for UPSERT testing
# --------------------------------------------------

@pytest.fixture
def upsert_test_data():

    df_existing = pd.DataFrame({

        "pr_number": [101, 102, 103],

        "title": ["Fix scheduler", "Fix API", "Update docs"],

        "state": ["closed", "open", "closed"],

        "author": ["dev_01", "dev_02", "dev_03"],

        "author_type": ["User", "User", "User"],

        "created_at": pd.to_datetime(
            ["2026-11-20", "2026-11-21", "2026-11-22"],
            utc=True
        ),

        "updated_at": pd.to_datetime(
            ["2026-12-01", "2026-12-02", "2026-12-05"],
            utc=True
        ),

        "closed_at": pd.to_datetime(
            ["2026-12-01", None, "2026-12-05"],
            utc=True
        ),

        "merged_at": pd.to_datetime(
            ["2026-12-01", None, "2026-12-05"],
            utc=True
        ),

        "author_association": ["CONTRIBUTOR"] * 3,

        "base_branch": ["main"] * 3,

        "head_branch": ["fix-1", "fix-2", "fix-3"],

        "draft": [False] * 3,

        "labels": ["[]"] * 3
    })

    return df_existing

# Test 17: Insert a new PR

def test_upsert_insert(upsert_test_data):

    df_existing = upsert_test_data

    df_incremental = df_existing.iloc[[0]].copy()

    df_incremental["pr_number"] = 104

    result = upsert_data(
        df_existing,
        df_incremental,
        logger
    )

    assert len(result) == 4

    assert 104 in result["pr_number"].values

    assert result["pr_number"].is_unique


# Test 18: Update an existing PR

def test_upsert_update(upsert_test_data):

    df_existing = upsert_test_data

    df_incremental = df_existing.iloc[[1]].copy()

    df_incremental["state"] = "closed"

    new_timestamp = pd.Timestamp(
        "2026-12-06",
        tz="UTC"
    )

    df_incremental["updated_at"] = new_timestamp

    df_incremental["closed_at"] = new_timestamp

    df_incremental["merged_at"] = new_timestamp

    result = upsert_data(
        df_existing,
        df_incremental,
        logger
    )

    updated_pr = result.loc[
        result["pr_number"] == 102
    ].iloc[0]

    assert len(result) == 3

    assert updated_pr["state"] == "closed"

    assert updated_pr["merged_at"] == new_timestamp


# Test 19: Reject an older record version

def test_upsert_older_record(upsert_test_data):

    df_existing = upsert_test_data

    df_incremental = df_existing.iloc[[2]].copy()

    older_timestamp = pd.Timestamp(
        "2026-12-03",
        tz="UTC"
    )

    df_incremental["updated_at"] = older_timestamp

    df_incremental["closed_at"] = older_timestamp

    df_incremental["merged_at"] = older_timestamp

    result = upsert_data(
        df_existing,
        df_incremental,
        logger
    )

    pd.testing.assert_frame_equal(
        result,
        df_existing
    )


# Test 20: Verify idempotency

def test_upsert_idempotency(upsert_test_data):

    df_existing = upsert_test_data

    df_incremental = df_existing.iloc[[0]].copy()

    df_incremental["pr_number"] = 104

    first_result = upsert_data(
        df_existing,
        df_incremental,
        logger
    )

    second_result = upsert_data(
        first_result,
        df_incremental,
        logger
    )

    pd.testing.assert_frame_equal(
        first_result,
        second_result
    )

    assert len(second_result) == 4

    assert second_result["pr_number"].is_unique


# Test 21: Empty incremental dataset

def test_upsert_empty_incremental(upsert_test_data):

    df_existing = upsert_test_data

    df_incremental = df_existing.iloc[0:0].copy()

    result = upsert_data(
        df_existing,
        df_incremental,
        logger
    )

    pd.testing.assert_frame_equal(
        result,
        df_existing
    )


# Test 22: Schema mismatch

def test_upsert_schema_mismatch(upsert_test_data):

    df_existing = upsert_test_data

    df_incremental = df_existing.drop(
        columns=["title"]
    )

    with pytest.raises(
        ValueError,
        match="Existing and incremental schema mismatch"
    ):

        upsert_data(
            df_existing,
            df_incremental,
            logger
        )


# Test 23: Empty existing dataset

def test_upsert_empty_existing(upsert_test_data):

    df_existing = upsert_test_data.iloc[0:0].copy()

    with pytest.raises(
        ValueError,
        match="Existing operational dataset is empty"
    ):

        upsert_data(
            df_existing,
            upsert_test_data,
            logger
        )


# Test 24: Same update timestamp

def test_upsert_same_timestamp(upsert_test_data):

    df_existing = upsert_test_data

    df_incremental = df_existing.iloc[[0]].copy()

    df_incremental["title"] = "Updated scheduler title"

    result = upsert_data(
        df_existing,
        df_incremental,
        logger
    )

    updated_pr = result.loc[
        result["pr_number"] == 101
    ].iloc[0]

    assert updated_pr["title"] == (
        "Updated scheduler title"
    )

    assert len(result) == 3

# Test 25: Accept open PR in incremental mode

def test_incremental_open_pr(upsert_test_data):

    df = upsert_test_data.iloc[[1]].copy()

    assert validate_data(
        df,
        logger,
        incremental=True
    ) is True


# Test 26: Closed PR without closure timestamp

def test_incremental_missing_closed_at(upsert_test_data):

    df = upsert_test_data.iloc[[0]].copy()

    df.loc[df.index[0], "closed_at"] = pd.NaT

    with pytest.raises(
        ValueError,
        match="Closed PRs missing closure timestamp"
    ):

        validate_data(
            df,
            logger,
            incremental=True
        )


# Test 27: Open PR with merge timestamp

def test_incremental_open_merged_pr(upsert_test_data):

    df = upsert_test_data.iloc[[1]].copy()

    df.loc[df.index[0], "merged_at"] = pd.Timestamp(
        "2026-12-02",
        tz="UTC"
    )

    with pytest.raises(
        ValueError,
        match="Open PRs with merge timestamp"
    ):

        validate_data(
            df,
            logger,
            incremental=True
        )


# Test 28: Accept records beyond historical end date

def test_incremental_new_date(upsert_test_data):

    df = upsert_test_data.iloc[[1]].copy()

    df["created_at"] = pd.Timestamp(
        "2026-12-03",
        tz="UTC"
    )

    df["updated_at"] = pd.Timestamp(
        "2026-12-04",
        tz="UTC"
    )

    assert validate_data(
        df,
        logger,
        incremental=True
    ) is True