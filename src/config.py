import os
from pathlib import Path
from dotenv import load_dotenv


# --------------------------------------------------
# 1. Project directory configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

LOG_DIR = PROJECT_ROOT / "logs"


# --------------------------------------------------
# 2. Environment configuration
# --------------------------------------------------

ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_PATH)

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")


# --------------------------------------------------
# 3. GitHub repository configuration
# --------------------------------------------------

OWNER = "apache"

REPO = "airflow"

API_URL = f"https://api.github.com/repos/{OWNER}/{REPO}/pulls"


# --------------------------------------------------
# 4. Historical extraction configuration
# --------------------------------------------------

START_DATE = "2026-04-01"

END_DATE = "2026-12-01"


# --------------------------------------------------
# 5. API request configuration
# --------------------------------------------------

PER_PAGE = 100

REQUEST_TIMEOUT = 30

REQUEST_DELAY = 1

MAX_RETRIES = 3

RETRY_DELAY = 5


# --------------------------------------------------
# 6. File storage configuration
# --------------------------------------------------

RAW_FILE_PATH = (
    RAW_DATA_DIR / "airflow_pull_requests_raw.json"
)

PROCESSED_FILE_PATH = (
    PROCESSED_DATA_DIR / "airflow_pull_requests.parquet"
)

METADATA_FILE_PATH = (
    RAW_DATA_DIR / "extraction_metadata.json"
)

LOG_FILE_PATH = LOG_DIR / "data_ingestion.log"

# Data quality configuration

MAX_INVALID_RECORD_PERCENTAGE = 1.0

QUARANTINE_DATA_DIR = DATA_DIR / "quarantine"

QUARANTINE_FILE_PATH = (
    QUARANTINE_DATA_DIR / "invalid_pull_requests.parquet"
)

# --------------------------------------------------
# Historical regression testing snapshot
# --------------------------------------------------

SNAPSHOT_DATA_DIR = (
    DATA_DIR / "snapshots" / "historical_v1"
)

SNAPSHOT_RAW_FILE_PATH = (
    SNAPSHOT_DATA_DIR
    / "airflow_pull_requests_raw.json"
)

SNAPSHOT_PROCESSED_FILE_PATH = (
    SNAPSHOT_DATA_DIR
    / "airflow_pull_requests.parquet"
)

SNAPSHOT_METADATA_FILE_PATH = (
    SNAPSHOT_DATA_DIR
    / "extraction_metadata.json"
)

# --------------------------------------------------
# Incremental ingestion configuration
# --------------------------------------------------

INCREMENTAL_DATA_DIR = DATA_DIR / "incremental"

WATERMARK_FILE_PATH = (
    INCREMENTAL_DATA_DIR / "watermark.json"
)

INCREMENTAL_RAW_FILE_PATH = (
    INCREMENTAL_DATA_DIR / "incremental_raw.json"
)

INCREMENTAL_METADATA_FILE_PATH = (
    INCREMENTAL_DATA_DIR / "incremental_metadata.json"
)

INITIAL_WATERMARK = "2026-12-01T00:00:00+00:00"

LOOKBACK_DAYS = 3


INCREMENTAL_QUARANTINE_FILE_PATH = (
    INCREMENTAL_DATA_DIR
    / "incremental_quarantine.parquet"
)