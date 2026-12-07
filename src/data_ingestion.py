import logging
import time
import requests
import json
import pandas as pd
from datetime import date, datetime, timezone
import os
import tempfile
import argparse
from src.config import (
    LOG_DIR,
    LOG_FILE_PATH,
    GITHUB_TOKEN,
    API_URL,
    START_DATE,
    END_DATE,
    PER_PAGE,
    REQUEST_TIMEOUT,
    REQUEST_DELAY,
    MAX_RETRIES,
    RETRY_DELAY,
    MAX_INVALID_RECORD_PERCENTAGE,
    QUARANTINE_DATA_DIR,
    QUARANTINE_FILE_PATH,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_FILE_PATH,
    PROCESSED_FILE_PATH,
    QUARANTINE_DATA_DIR,
    QUARANTINE_FILE_PATH,
    OWNER,
    REPO,
    METADATA_FILE_PATH,
    SNAPSHOT_RAW_FILE_PATH
)

# --------------------------------------------------
# 1. Logging configuration
# --------------------------------------------------

def setup_logging():

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                LOG_FILE_PATH,
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger(__name__)

# --------------------------------------------------
# 2. Configuration validation
# --------------------------------------------------

def validate_config(logger):

    logger.info("Validating pipeline configuration")

    try:

        if not GITHUB_TOKEN or not GITHUB_TOKEN.strip():
            raise ValueError(
                "GitHub token not found"
            )

        start_date = date.fromisoformat(START_DATE)
        end_date = date.fromisoformat(END_DATE)

        if start_date >= end_date:
            raise ValueError(
                "START_DATE must be earlier than END_DATE"
            )

        if not 1 <= PER_PAGE <= 100:
            raise ValueError(
                "PER_PAGE must be between 1 and 100"
            )

        if REQUEST_TIMEOUT <= 0:
            raise ValueError(
                "REQUEST_TIMEOUT must be greater than zero"
            )

        if REQUEST_DELAY < 0:
            raise ValueError(
                "REQUEST_DELAY cannot be negative"
            )

        if MAX_RETRIES < 0:
            raise ValueError(
                "MAX_RETRIES cannot be negative"
            )

        if RETRY_DELAY <= 0:
            raise ValueError(
                "RETRY_DELAY must be greater than zero"
            )

    except (ValueError, TypeError) as e:

        logger.error(f"Configuration validation failed: {e}")

        raise

    else:

        logger.info("Configuration validation successful")

# --------------------------------------------------
# 3. Retry waiting time calculation
# --------------------------------------------------

def get_retry_wait_time(retry_number, response=None):

    wait_time = RETRY_DELAY * (2 ** (retry_number - 1))

    if response is not None:

        retry_after = response.headers.get("Retry-After")

        remaining = response.headers.get(
            "X-RateLimit-Remaining"
        )

        reset_time = response.headers.get(
            "X-RateLimit-Reset"
        )

        if retry_after is not None:

            wait_time = max(
                wait_time,
                float(retry_after)
            )

        if remaining == "0" and reset_time is not None:

            reset_wait = max(
                0,
                int(reset_time) - time.time()
            ) + 1

            wait_time = max(
                wait_time,
                reset_wait
            )

        elif (
            response.status_code in (403, 429)
            and retry_after is None
        ):

            wait_time = max(
                wait_time,
                60 * (2 ** (retry_number - 1))
            )

    return wait_time


# --------------------------------------------------
# 4. API request with automatic retries
# --------------------------------------------------

def make_api_request(api_url, headers, params, logger):

    total_attempts = MAX_RETRIES + 1

    for attempt in range(1, total_attempts + 1):

        response = None

        try:

            logger.info(
                f"API request attempt {attempt}/{total_attempts}"
            )

            response = requests.get(
                api_url,
                headers=headers,
                params=params,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            logger.info("API request successful")

            return response

        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout
        ) as e:

            logger.warning(
                f"Network failure: {type(e).__name__}"
            )

            if attempt == total_attempts:

                logger.error("All API attempts exhausted")

                raise

        except requests.exceptions.HTTPError as e:

            status_code = response.status_code

            is_rate_limited = (
                status_code == 429
                or (
                    status_code == 403
                    and (
                        response.headers.get(
                            "X-RateLimit-Remaining"
                        ) == "0"
                        or response.headers.get(
                            "Retry-After"
                        ) is not None
                        or "rate limit" in response.text.lower()
                    )
                )
            )

            is_retryable = (
                is_rate_limited
                or status_code in (500, 502, 503, 504)
            )

            if not is_retryable:

                logger.error(
                    f"Non-retryable HTTP error: {status_code}"
                )

                raise

            logger.warning(
                f"Retryable HTTP error: {status_code}"
            )

            if attempt == total_attempts:

                logger.error("All API attempts exhausted")

                raise

        except requests.exceptions.RequestException as e:

            logger.error(
                f"Unexpected API failure: {type(e).__name__}"
            )

            raise

        wait_time = get_retry_wait_time(
            attempt,
            response
        )

        logger.info(
            f"Retrying after {wait_time:.2f} seconds"
        )

        time.sleep(wait_time)

# --------------------------------------------------
# 5. Historical PR data extraction
# --------------------------------------------------

def fetch_historical_prs(
    api_url,
    headers,
    start_date,
    end_date,
    logger,
    state="closed"
):

    start_date = date.fromisoformat(start_date)
    end_date = date.fromisoformat(end_date)

    all_records = []

    page = 1

    logger.info(
        f"Starting historical extraction: "
        f"{start_date} to {end_date} (exclusive)"
    )

    while True:

        params = {
            "state": state,
            "per_page": PER_PAGE,
            "page": page,
            "sort": "created",
            "direction": "desc"
        }

        response = make_api_request(
            api_url,
            headers,
            params,
            logger
        )

        records = response.json()

        if not isinstance(records, list):
            raise ValueError(
                "Unexpected API response format"
            )

        if not records:

            logger.info("No more records available")

            break

        page_records = []

        for record in records:

            created_date = date.fromisoformat(
                record["created_at"][:10]
            )

            if start_date <= created_date < end_date:

                page_records.append(record)

        all_records.extend(page_records)

        oldest_created_date = min(
            date.fromisoformat(
                record["created_at"][:10]
            )
            for record in records
        )

        logger.info(
            f"Page {page} | "
            f"Received: {len(records)} | "
            f"Selected: {len(page_records)} | "
            f"Total: {len(all_records)} | "
            f"Oldest date: {oldest_created_date} | "
            f"API remaining: "
            f"{response.headers.get('X-RateLimit-Remaining')}"
        )

        if oldest_created_date < start_date:

            logger.info(
                "Historical start date reached"
            )

            break

        if "next" not in response.links:

            logger.info("Last API page reached")

            break

        page += 1

        time.sleep(REQUEST_DELAY)

    if not all_records:

        logger.error(
            "No PR records extracted for the given date range"
        )

        raise ValueError(
            "Historical extraction returned an empty dataset"
        )

    logger.info(
        f"Historical extraction completed. "
        f"Total records: {len(all_records)}"
    )

    return all_records


# --------------------------------------------------
# 6. Data transformation
# --------------------------------------------------

def transform_data(all_records, logger):

    logger.info("Starting data transformation")

    if not all_records:

        logger.error("Raw dataset is empty")

        raise ValueError("Raw dataset is empty")

    # Flatten nested JSON

    df_raw = pd.json_normalize(all_records)

    logger.info(
        f"Raw dataset shape: {df_raw.shape}"
    )

    # Select required columns

    required_columns = [
        "number",
        "title",
        "state",
        "user.login",
        "user.type",
        "created_at",
        "updated_at",
        "closed_at",
        "merged_at",
        "author_association",
        "base.ref",
        "head.ref",
        "draft",
        "labels"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df_raw.columns
    ]

    if missing_columns:

        logger.error(
            f"Missing required columns: {missing_columns}"
        )

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df_processed = df_raw[required_columns].copy()

    # Remove duplicate PR records

    duplicate_count = (
        df_processed["number"].duplicated().sum()
    )

    logger.info(
        f"Duplicate PR records identified: {duplicate_count}"
    )

    df_processed = df_processed.drop_duplicates(
        subset=["number"],
        keep="first"
    )

    # Rename columns

    df_processed = df_processed.rename(
        columns={
            "number": "pr_number",
            "user.login": "author",
            "user.type": "author_type",
            "base.ref": "base_branch",
            "head.ref": "head_branch"
        }
    )

    # Convert timestamp columns

    datetime_columns = [
        "created_at",
        "updated_at",
        "closed_at",
        "merged_at"
    ]

    for column in datetime_columns:

        df_processed[column] = pd.to_datetime(
            df_processed[column],
            utc=True,
            errors="coerce"
        )

    # Convert labels into JSON strings

    df_processed["labels"] = (
        df_processed["labels"].apply(
            lambda value: json.dumps(
                value,
                ensure_ascii=False
            )
        )
    )

    # Reset DataFrame index

    df_processed = df_processed.reset_index(
        drop=True
    )

    logger.info(
        f"Processed dataset shape: {df_processed.shape}"
    )

    logger.info("Data transformation completed")

    return df_processed

# --------------------------------------------------
# 7. Data quarantine
# --------------------------------------------------

def quarantine_invalid_records(df, logger):

    logger.info("Starting data quarantine screening")

    if df.empty:

        logger.error("Cannot screen an empty dataset")

        raise ValueError(
            "Cannot screen an empty dataset"
        )

    # Validate required screening columns

    required_columns = [
        "created_at",
        "closed_at",
        "merged_at",
        "updated_at"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        logger.error(
            f"Missing quarantine columns: {missing_columns}"
        )

        raise ValueError(
            f"Missing quarantine columns: {missing_columns}"
        )

    # Identify chronological inconsistencies

    invalid_closed = (
        df["closed_at"] < df["created_at"]
    )

    invalid_merged = (
        df["merged_at"].notna()
        & (df["merged_at"] < df["created_at"])
    )

    invalid_updated = (
        df["updated_at"] < df["created_at"]
    )

    # Combine all invalid record conditions

    invalid_mask = (
        invalid_closed
        | invalid_merged
        | invalid_updated
    )

    # Separate accepted and rejected records

    df_valid = df.loc[~invalid_mask].copy()

    df_quarantine = df.loc[invalid_mask].copy()

    # Assign rejection reasons

    df_quarantine["rejection_reason"] = ""

    df_quarantine.loc[
        invalid_closed.loc[df_quarantine.index],
        "rejection_reason"
    ] += "Closed before creation; "

    df_quarantine.loc[
        invalid_merged.loc[df_quarantine.index],
        "rejection_reason"
    ] += "Merged before creation; "

    df_quarantine.loc[
        invalid_updated.loc[df_quarantine.index],
        "rejection_reason"
    ] += "Updated before creation; "

    df_quarantine["rejection_reason"] = (
        df_quarantine["rejection_reason"]
        .str.rstrip("; ")
    )

    # Calculate invalid record percentage

    total_records = len(df)

    invalid_count = len(df_quarantine)

    invalid_percentage = (
        invalid_count / total_records
    ) * 100

    logger.info(
        f"Total incoming records: {total_records}"
    )

    logger.info(
        f"Invalid records identified: {invalid_count}"
    )

    logger.info(
        f"Invalid record percentage: "
        f"{invalid_percentage:.4f}%"
    )

    # Validate data quality threshold

    if (
        invalid_percentage > MAX_INVALID_RECORD_PERCENTAGE
        or df_valid.empty
    ):

        logger.error(
            "Data quality threshold exceeded "
            "or no valid records remain"
        )

        raise ValueError(
            "Data quality threshold exceeded "
            "or no valid records remain"
        )

    if invalid_count > 0:

        logger.warning(
            f"{invalid_count} records identified "
            f"for quarantine"
        )

    # Reset indexes

    df_valid = df_valid.reset_index(drop=True)

    df_quarantine = df_quarantine.reset_index(
        drop=True
    )

    logger.info(
        f"Accepted records: {len(df_valid)}"
    )

    logger.info("Data quarantine screening completed")

    return df_valid, df_quarantine

# --------------------------------------------------
# 8. Data quality validation
# --------------------------------------------------

def validate_data(df, logger, incremental=False):

    logger.info("Starting data quality validation")

    required_columns = [
        "pr_number",
        "title",
        "state",
        "author",
        "author_type",
        "created_at",
        "updated_at",
        "closed_at",
        "merged_at",
        "author_association",
        "base_branch",
        "head_branch",
        "draft",
        "labels"
    ]

    mandatory_columns = [
        "pr_number",
        "author",
        "state",
        "created_at",
        "updated_at"
    ]

    if not incremental:
        mandatory_columns.append("closed_at")

    try:

        # 1. Validate empty dataset

        if df.empty:

            raise ValueError(
                "Processed dataset is empty"
            )

        # 2. Validate required columns

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        # 3. Validate mandatory null values

        for column in mandatory_columns:

            null_count = df[column].isna().sum()

            if null_count > 0:

                raise ValueError(
                    f"Mandatory column {column} "
                    f"contains {null_count} null values"
                )

        # 4. Validate duplicate PR numbers

        duplicate_count = (
            df["pr_number"].duplicated().sum()
        )

        if duplicate_count > 0:

            raise ValueError(
                f"Duplicate PR records found: "
                f"{duplicate_count}"
            )

        # 5. Validate PR state

        allowed_states = (
            ["open", "closed"]
            if incremental
            else ["closed"]
        )

        invalid_state_count = (
            ~df["state"].isin(allowed_states)
        ).sum()

        if invalid_state_count > 0:

            raise ValueError(
                f"Invalid PR states found: "
                f"{invalid_state_count}"
            )

        # Closed PRs must have a closure timestamp

        missing_closed_count = (
            (df["state"] == "closed")
            & df["closed_at"].isna()
        ).sum()

        if missing_closed_count > 0:

            raise ValueError(
                f"Closed PRs missing closure timestamp: "
                f"{missing_closed_count}"
            )

        # Open PRs must not have a merge timestamp

        invalid_open_merged_count = (
            (df["state"] == "open")
            & df["merged_at"].notna()
        ).sum()

        if invalid_open_merged_count > 0:

            raise ValueError(
                f"Open PRs with merge timestamp: "
                f"{invalid_open_merged_count}"
            )

        # 6. Validate chronological consistency

        invalid_closed_count = (
            df["closed_at"] < df["created_at"]
        ).sum()

        if invalid_closed_count > 0:

            raise ValueError(
                f"PRs closed before creation: "
                f"{invalid_closed_count}"
            )

        invalid_merged_count = (
            df["merged_at"].notna()
            & (df["merged_at"] < df["created_at"])
        ).sum()

        if invalid_merged_count > 0:

            raise ValueError(
                f"PRs merged before creation: "
                f"{invalid_merged_count}"
            )

        invalid_updated_count = (
            df["updated_at"] < df["created_at"]
        ).sum()

        if invalid_updated_count > 0:

            raise ValueError(
                f"PRs updated before creation: "
                f"{invalid_updated_count}"
            )

        # 7. Validate historical date range

                # 7. Validate extraction date range

        start_date = pd.Timestamp(
            START_DATE,
            tz="UTC"
        )

        if incremental:

            invalid_date_count = (
                df["created_at"] < start_date
            ).sum()

        else:

            end_date = pd.Timestamp(
                END_DATE,
                tz="UTC"
            )

            invalid_date_count = (
                (df["created_at"] < start_date)
                | (df["created_at"] >= end_date)
            ).sum()

        if invalid_date_count > 0:

            raise ValueError(
                f"PRs outside extraction date range: "
                f"{invalid_date_count}"
            )

    except (ValueError, TypeError) as e:

        logger.error(
            f"Data quality validation failed: {e}"
        )

        raise

    else:

        logger.info(
            "Data quality validation successful"
        )

        logger.info(
            f"Total validated records: {len(df)}"
        )

        return True

# --------------------------------------------------
# Atomic JSON file writing
# --------------------------------------------------

def write_json_atomic(data, file_path):

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=file_path.parent,
            suffix=".tmp",
            delete=False
        ) as file:

            temporary_path = file.name

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )

        os.replace(
            temporary_path,
            file_path
        )

    finally:

        if (
            temporary_path is not None
            and os.path.exists(temporary_path)
        ):

            os.remove(temporary_path)

# --------------------------------------------------
# Atomic Parquet file writing
# --------------------------------------------------

def write_parquet_atomic(df, file_path):

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=file_path.parent,
            suffix=".parquet",
            delete=False
        ) as file:

            temporary_path = file.name

        df.to_parquet(
            temporary_path,
            index=False,
            compression="snappy"
        )

        os.replace(
            temporary_path,
            file_path
        )

    finally:

        if (
            temporary_path is not None
            and os.path.exists(temporary_path)
        ):

            os.remove(temporary_path)

# --------------------------------------------------
# 9. Data storage
# --------------------------------------------------

def save_data(
    all_records,
    df_valid,
    df_quarantine,
    logger
):

    logger.info("Starting data storage")

    try:

        RAW_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        PROCESSED_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        QUARANTINE_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save raw JSON safely

        write_json_atomic(
            all_records,
            RAW_FILE_PATH
        )

        logger.info(
            f"Raw JSON saved: {RAW_FILE_PATH}"
        )

        # Save validated Parquet safely

        write_parquet_atomic(
            df_valid,
            PROCESSED_FILE_PATH
        )

        logger.info(
            f"Processed Parquet saved: "
            f"{PROCESSED_FILE_PATH}"
        )

        # Save quarantine Parquet safely

        write_parquet_atomic(
            df_quarantine,
            QUARANTINE_FILE_PATH
        )

        logger.info(
            f"Quarantine Parquet saved: "
            f"{QUARANTINE_FILE_PATH}"
        )

    except Exception:

        logger.exception("Data storage failed")

        raise

    else:

        logger.info("Data storage completed successfully")

# --------------------------------------------------
# 10. Extraction metadata
# --------------------------------------------------

def save_metadata(
    all_records,
    df_transformed,
    df_valid,
    df_quarantine,
    execution_start_time,
    logger,
    mode="api"
):

    logger.info("Starting metadata generation")

    try:

        execution_end_time = datetime.now(timezone.utc)

        execution_duration = (
            execution_end_time - execution_start_time
        ).total_seconds()

        total_raw_records = len(all_records)

        total_transformed_records = len(df_transformed)

        total_valid_records = len(df_valid)

        total_quarantined_records = len(df_quarantine)

        duplicates_removed = (
            total_raw_records - total_transformed_records
        )

        invalid_percentage = (
            total_quarantined_records
            / total_transformed_records
        ) * 100

        data_quality_percentage = (
            total_valid_records
            / total_transformed_records
        ) * 100

        metadata = {

            "repository": f"{OWNER}/{REPO}",

            "source": "GitHub API",

            "execution_mode": mode,

            "input_source": (
                "GitHub API"
                if mode == "api"
                else "Historical snapshot"
            ),

            "load_type": "full",

            "start_date": START_DATE,

            "end_date_exclusive": END_DATE,

            "execution_start_time":
                execution_start_time.isoformat(),

            "execution_end_time":
                execution_end_time.isoformat(),

            "execution_duration_seconds":
                round(execution_duration, 2),

            "total_raw_records":
                total_raw_records,

            "total_transformed_records":
                total_transformed_records,

            "duplicates_removed":
                duplicates_removed,

            "total_valid_records":
                total_valid_records,

            "total_quarantined_records":
                total_quarantined_records,

            "invalid_record_percentage":
                round(invalid_percentage, 4),

            "data_quality_percentage":
                round(data_quality_percentage, 4),

            "quality_threshold_percentage":
                MAX_INVALID_RECORD_PERCENTAGE,

            "total_merged_records":
                int(df_valid["merged_at"].notna().sum()),

            "total_unmerged_records":
                int(df_valid["merged_at"].isna().sum()),

            "raw_file_size_bytes":
                RAW_FILE_PATH.stat().st_size,

            "processed_file_size_bytes":
                PROCESSED_FILE_PATH.stat().st_size,

            "quarantine_file_size_bytes":
                QUARANTINE_FILE_PATH.stat().st_size,

            "status": "success"
        }

        METADATA_FILE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        write_json_atomic(
            metadata,
            METADATA_FILE_PATH
        )

        logger.info(
            f"Metadata saved: {METADATA_FILE_PATH}"
        )

        logger.info("Metadata generation completed")

        return metadata

    except Exception:

        logger.exception("Metadata generation failed")

        raise


# --------------------------------------------------
# 11. Historical pipeline orchestration
# --------------------------------------------------

def main(mode="api"):

    logger = setup_logging()

    execution_start_time = datetime.now(timezone.utc)

    logger.info("=" * 60)

    logger.info("Historical data ingestion started")

    logger.info("=" * 60)

    try:

        # Step 1: Validate execution mode

        if mode not in ("api", "local"):

            raise ValueError(
                f"Invalid execution mode: {mode}"
            )

        logger.info(f"Execution mode: {mode}")

        # Step 2: Load raw historical data

        if mode == "api":

            validate_config(logger)

            headers = {
                "Authorization": f"Bearer {GITHUB_TOKEN}",
                "Accept": "application/vnd.github+json"
            }

            all_records = fetch_historical_prs(
                API_URL,
                headers,
                START_DATE,
                END_DATE,
                logger
            )

        else:

            logger.info(
                "Loading historical data from local snapshot"
            )

            with open(
                SNAPSHOT_RAW_FILE_PATH,
                "r",
                encoding="utf-8"
            ) as file:

                all_records = json.load(file)

            logger.info(
                f"Local records loaded: {len(all_records)}"
            )

        # Step 4: Transform raw data

        df_transformed = transform_data(
            all_records,
            logger
        )

        # Step 5: Quarantine invalid records

        df_valid, df_quarantine = (
            quarantine_invalid_records(
                df_transformed,
                logger
            )
        )

        # Step 6: Validate accepted data

        validate_data(
            df_valid,
            logger
        )

        # Step 7: Save datasets

        save_data(
            all_records,
            df_valid,
            df_quarantine,
            logger
        )

        # Step 8: Save execution metadata

        metadata = save_metadata(
            all_records,
            df_transformed,
            df_valid,
            df_quarantine,
            execution_start_time,
            logger,
            mode=mode

        )

        logger.info("=" * 60)

        logger.info(
            "Historical data ingestion completed successfully"
        )

        logger.info("=" * 60)

        return metadata

    except Exception:

        logger.exception(
            "Historical data ingestion pipeline failed"
        )

        raise

# --------------------------------------------------
# Test logging configuration
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Historical PR ingestion pipeline"
    )

    parser.add_argument(
        "--mode",
        choices=["api", "local"],
        required=True,
        help="Select historical data ingestion mode"
    )

    args = parser.parse_args()

    main(mode=args.mode)
