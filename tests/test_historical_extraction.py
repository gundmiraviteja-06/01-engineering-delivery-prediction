import logging

import pytest

from unittest.mock import patch, MagicMock, call

from src.data_ingestion import fetch_historical_prs


logger = logging.getLogger(__name__)


# Test 1: Pagination and historical date filtering

def test_historical_date_filtering():

    page1 = MagicMock()

    page1.json.return_value = [
        {"number": 109, "created_at": "2026-12-03T10:00:00Z"},
        {"number": 108, "created_at": "2026-12-01T10:00:00Z"},
        {"number": 107, "created_at": "2026-11-28T10:00:00Z"}
    ]

    page1.links = {"next": {}}


    page2 = MagicMock()

    page2.json.return_value = [
        {"number": 106, "created_at": "2026-10-15T10:00:00Z"},
        {"number": 105, "created_at": "2026-08-10T10:00:00Z"},
        {"number": 104, "created_at": "2026-06-15T10:00:00Z"}
    ]

    page2.links = {"next": {}}


    page3 = MagicMock()

    page3.json.return_value = [
        {"number": 103, "created_at": "2026-04-01T10:00:00Z"},
        {"number": 102, "created_at": "2026-03-28T10:00:00Z"},
        {"number": 101, "created_at": "2026-03-25T10:00:00Z"}
    ]

    page3.links = {"next": {}}


    with patch(
        "src.data_ingestion.make_api_request"
    ) as mock_request:

        with patch(
            "src.data_ingestion.time.sleep"
        ) as mock_sleep:

            mock_request.side_effect = [
                page1,
                page2,
                page3
            ]

            records = fetch_historical_prs(
                api_url="https://api.github.com",
                headers={},
                start_date="2026-04-01",
                end_date="2026-12-01",
                logger=logger
            )

            pr_numbers = [
                record["number"]
                for record in records
            ]

            assert len(records) == 5

            assert pr_numbers == [
                107, 106, 105, 104, 103
            ]

            assert mock_request.call_count == 3

            requested_pages = [
                request.args[2]["page"]
                for request in mock_request.call_args_list
            ]

            assert requested_pages == [1, 2, 3]

            assert mock_sleep.call_args_list == [
                call(1),
                call(1)
            ]

# Test 2: Stop when no next page is available

def test_no_next_page():

    page1 = MagicMock()

    page1.json.return_value = [
        {
            "number": 101,
            "created_at": "2026-08-15T10:00:00Z"
        },
        {
            "number": 100,
            "created_at": "2026-07-10T10:00:00Z"
        }
    ]

    page1.links = {}

    with patch(
        "src.data_ingestion.make_api_request"
    ) as mock_request:

        with patch(
            "src.data_ingestion.time.sleep"
        ) as mock_sleep:

            mock_request.return_value = page1

            records = fetch_historical_prs(
                api_url="https://api.github.com",
                headers={},
                start_date="2026-04-01",
                end_date="2026-12-01",
                logger=logger
            )

            assert len(records) == 2

            assert mock_request.call_count == 1

            mock_sleep.assert_not_called()

# Test 3: Empty historical dataset

def test_empty_dataset():

    response = MagicMock()

    response.json.return_value = []

    response.links = {}

    with patch(
        "src.data_ingestion.make_api_request"
    ) as mock_request:

        mock_request.return_value = response

        with pytest.raises(
            ValueError,
            match="Historical extraction returned an empty dataset"
        ):

            fetch_historical_prs(
                api_url="https://api.github.com",
                headers={},
                start_date="2026-04-01",
                end_date="2026-12-01",
                logger=logger
            )

        assert mock_request.call_count == 1

# Test 4: Invalid API response format

def test_invalid_response_format():

    response = MagicMock()

    response.json.return_value = {
        "message": "Unexpected API response"
    }

    with patch(
        "src.data_ingestion.make_api_request"
    ) as mock_request:

        mock_request.return_value = response

        with pytest.raises(
            ValueError,
            match="Unexpected API response format"
        ):

            fetch_historical_prs(
                api_url="https://api.github.com",
                headers={},
                start_date="2026-04-01",
                end_date="2026-12-01",
                logger=logger
            )

        assert mock_request.call_count == 1