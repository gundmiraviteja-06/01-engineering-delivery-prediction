import logging
import requests
import pytest

from requests import Response
from unittest.mock import patch, call

from src.data_ingestion import make_api_request


logger = logging.getLogger(__name__)

API_URL = "https://api.github.com"


# --------------------------------------------------
# Test 1: Connection failure and recovery
# --------------------------------------------------

def test_connection_failure_recovery():

    success_response = Response()
    success_response.status_code = 200

    with patch("src.data_ingestion.requests.get") as mock_get:

        with patch("src.data_ingestion.time.sleep") as mock_sleep:

            mock_get.side_effect = [
                requests.exceptions.ConnectionError(),
                requests.exceptions.ConnectionError(),
                success_response
            ]

            response = make_api_request(
                API_URL, {}, {}, logger
            )

            assert response.status_code == 200

            assert mock_get.call_count == 3

            assert mock_sleep.call_args_list == [
                call(5),
                call(10)
            ]


# --------------------------------------------------
# Test 2: HTTP 503 failure and recovery
# --------------------------------------------------

def test_server_failure_recovery():

    server_error = Response()
    server_error.status_code = 503

    success_response = Response()
    success_response.status_code = 200

    with patch("src.data_ingestion.requests.get") as mock_get:

        with patch("src.data_ingestion.time.sleep") as mock_sleep:

            mock_get.side_effect = [
                server_error,
                server_error,
                server_error,
                success_response
            ]

            response = make_api_request(
                API_URL, {}, {}, logger
            )

            assert response.status_code == 200

            assert mock_get.call_count == 4

            assert mock_sleep.call_args_list == [
                call(5),
                call(10),
                call(20)
            ]


# --------------------------------------------------
# Test 3: HTTP 401 - Unauthorized
# --------------------------------------------------

def test_unauthorized_failure():

    unauthorized_response = Response()
    unauthorized_response.status_code = 401

    with patch("src.data_ingestion.requests.get") as mock_get:

        with patch("src.data_ingestion.time.sleep") as mock_sleep:

            mock_get.return_value = unauthorized_response

            with pytest.raises(requests.exceptions.HTTPError) as exc:

                make_api_request(
                    API_URL, {}, {}, logger
                )

            assert exc.value.response.status_code == 401

            assert mock_get.call_count == 1

            mock_sleep.assert_not_called()


# --------------------------------------------------
# Test 4: HTTP 429 - Rate limit
# --------------------------------------------------

def test_rate_limit_recovery():

    rate_limit_response = Response()
    rate_limit_response.status_code = 429

    rate_limit_response.headers["Retry-After"] = "180"

    rate_limit_response.headers[
        "X-RateLimit-Remaining"
    ] = "3500"

    success_response = Response()
    success_response.status_code = 200

    with patch("src.data_ingestion.requests.get") as mock_get:

        with patch("src.data_ingestion.time.sleep") as mock_sleep:

            mock_get.side_effect = [
                rate_limit_response,
                success_response
            ]

            response = make_api_request(
                API_URL, {}, {}, logger
            )

            assert response.status_code == 200

            assert mock_get.call_count == 2

            assert mock_sleep.call_args_list == [
                call(180)
            ]


# --------------------------------------------------
# Test 5: All retry attempts exhausted
# --------------------------------------------------

def test_all_retries_exhausted():

    with patch("src.data_ingestion.requests.get") as mock_get:

        with patch("src.data_ingestion.time.sleep") as mock_sleep:

            mock_get.side_effect = requests.exceptions.Timeout(
                "Simulated persistent API timeout"
            )

            with pytest.raises(requests.exceptions.Timeout):

                make_api_request(
                    API_URL, {}, {}, logger
                )

            assert mock_get.call_count == 4

            assert mock_sleep.call_args_list == [
                call(5),
                call(10),
                call(20)
            ]