import time

from requests import Response
from unittest.mock import patch

from src.data_ingestion import get_retry_wait_time


# Test 1: Normal exponential backoff

def test_exponential_backoff():

    assert get_retry_wait_time(1) == 5
    assert get_retry_wait_time(2) == 10
    assert get_retry_wait_time(3) == 20


# Test 2: Secondary rate limit with Retry-After

def test_secondary_rate_limit_with_header():

    response = Response()

    response.status_code = 429

    response.headers["Retry-After"] = "180"

    response.headers["X-RateLimit-Remaining"] = "3500"

    assert get_retry_wait_time(1, response) == 180


# Test 3: Primary rate-limit exhaustion

def test_primary_rate_limit():

    response = Response()

    response.status_code = 403

    response.headers["X-RateLimit-Remaining"] = "0"

    response.headers["X-RateLimit-Reset"] = "1001200"

    with patch("src.data_ingestion.time.time") as mock_time:

        mock_time.return_value = 1000000

        assert get_retry_wait_time(1, response) == 1201


# Test 4: Secondary rate limit without Retry-After

def test_secondary_rate_limit_without_header():

    response = Response()

    response.status_code = 429

    response.headers["X-RateLimit-Remaining"] = "3500"

    assert get_retry_wait_time(1, response) == 60

    assert get_retry_wait_time(2, response) == 120

    assert get_retry_wait_time(3, response) == 240