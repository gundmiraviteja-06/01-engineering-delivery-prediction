import json
import time
import pandas as pd
from datetime import datetime, timezone, timedelta
import argparse
from src.config import (
    INITIAL_WATERMARK,
    WATERMARK_FILE_PATH,
    LOOKBACK_DAYS,
    API_URL,
    GITHUB_TOKEN,
    PER_PAGE,
    REQUEST_DELAY,
    START_DATE,
    INCREMENTAL_DATA_DIR,
    INCREMENTAL_RAW_FILE_PATH,
    INCREMENTAL_QUARANTINE_FILE_PATH,
    PROCESSED_DATA_DIR,
    PROCESSED_FILE_PATH,
    INCREMENTAL_METADATA_FILE_PATH,
    MAX_INVALID_RECORD_PERCENTAGE
)

from src.data_ingestion import (
    write_json_atomic,
    write_parquet_atomic,
    make_api_request,
    transform_data,
    quarantine_invalid_records,
    validate_data,
    fetch_historical_prs,
    setup_logging,
    validate_config
)
# --------------------------------------------------
# 1. Parse and validate watermark
# --------------------------------------------------

def parse_watermark(value):

    watermark = datetime.fromisoformat(value)

    if watermark.tzinfo is None:

        raise ValueError(
            "Watermark must contain timezone information"
        )

    return watermark.astimezone(timezone.utc)

# --------------------------------------------------
# 2. Load previous successful watermark
# --------------------------------------------------

def load_watermark(logger):

    logger.info("Loading incremental watermark")

    if not WATERMARK_FILE_PATH.exists():

        watermark = parse_watermark(
            INITIAL_WATERMARK
        )

        logger.info(
            f"Using initial watermark: {watermark}"
        )

        return watermark

    with open(
        WATERMARK_FILE_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        watermark_data = json.load(file)

    watermark = parse_watermark(
        watermark_data["last_successful_watermark"]
    )

    logger.info(
        f"Previous successful watermark: {watermark}"
    )

    return watermark


# --------------------------------------------------
# 3. Calculate incremental extraction window
# --------------------------------------------------

def get_extraction_window(watermark, logger):

    if LOOKBACK_DAYS < 0:

        raise ValueError(
            "Lookback days cannot be negative"
        )

    extraction_end_time = datetime.now(
        timezone.utc
    )

    if watermark > extraction_end_time:

        raise ValueError(
            "Watermark cannot be in the future"
        )

    extraction_start_time = (
        watermark - timedelta(days=LOOKBACK_DAYS)
    )

    logger.info(
        f"Extraction start: {extraction_start_time}"
    )

    logger.info(
        f"Extraction end: {extraction_end_time}"
    )

    return extraction_start_time, extraction_end_time

# --------------------------------------------------
# 4. Save successful extraction watermark
# --------------------------------------------------

def save_watermark(watermark, logger):

    watermark = parse_watermark(
        watermark.isoformat()
    )

    if watermark > datetime.now(timezone.utc):

        raise ValueError(
            "Watermark cannot be in the future"
        )

    previous_watermark = load_watermark(logger)

    if watermark < previous_watermark:

        raise ValueError(
            "Watermark cannot move backwards"
        )

    WATERMARK_FILE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    watermark_data = {

        "last_successful_watermark":
            watermark.isoformat(),

        "saved_at":
            datetime.now(timezone.utc).isoformat(),

        "status": "success"

    }

    write_json_atomic(
        watermark_data,
        WATERMARK_FILE_PATH
    )

    logger.info(
        f"Watermark saved successfully: {watermark}"
    )

    return watermark_data

# --------------------------------------------------
# 5. Incremental PR extraction
# --------------------------------------------------

def fetch_incremental_prs(
    api_url,
    headers,
    extraction_start_time,
    extraction_end_time,
    logger
):

    logger.info("Starting incremental PR extraction")

    if extraction_start_time >= extraction_end_time:

        raise ValueError(
            "Invalid incremental extraction window"
        )

    project_start_time = parse_watermark(
        f"{START_DATE}T00:00:00+00:00"
    )

    all_records = []

    page = 1

    while True:

        params = {

            "state": "all",

            "per_page": PER_PAGE,

            "page": page,

            "sort": "updated",

            "direction": "desc"

        }

        response = make_api_request(
            api_url,
            headers,
            params,
            logger
        )

        page_records = response.json()

        if not isinstance(page_records, list):

            raise ValueError(
                "Unexpected API response format"
            )

        if not page_records:

            logger.info("No more API records available")

            break

        filtered_records = []

        page_update_times = []

        for record in page_records:

            updated_at = parse_watermark(
                record["updated_at"]
            )

            created_at = parse_watermark(
                record["created_at"]
            )

            page_update_times.append(updated_at)

            if (
                extraction_start_time
                <= updated_at
                < extraction_end_time

                and created_at >= project_start_time
            ):

                filtered_records.append(record)

        all_records.extend(filtered_records)

        oldest_updated_at = min(page_update_times)

        logger.info(
            f"Page {page}: "
            f"Received={len(page_records)}, "
            f"Selected={len(filtered_records)}, "
            f"Total selected={len(all_records)}"
        )

        logger.info(
            f"Oldest update on page: {oldest_updated_at}"
        )

        # Stop when older records are reached

        if oldest_updated_at < extraction_start_time:

            logger.info(
                "Incremental extraction boundary reached"
            )

            break

        # Stop when next page is unavailable

        if "next" not in response.links:

            logger.info("Last API page reached")

            break

        page += 1

        time.sleep(REQUEST_DELAY)

    logger.info(
        f"Incremental extraction completed: "
        f"{len(all_records)} records"
    )

    return all_records



# --------------------------------------------------
# 6. Incremental UPSERT
# --------------------------------------------------

def upsert_data(
    df_existing,
    df_incremental,
    logger
):

    logger.info("Starting incremental UPSERT")

    try:

        # Check existing dataset

        if df_existing.empty:

            raise ValueError(
                "Existing operational dataset is empty"
            )

        # Validate existing dataset

        validate_data(
            df_existing,
            logger,
            incremental=True
        )

        # Handle empty incremental dataset

        if df_incremental.empty:

            logger.info(
                "No incremental records to upsert"
            )

            return df_existing.copy()

        # Check schema compatibility

        if set(df_existing.columns) != set(
            df_incremental.columns
        ):

            raise ValueError(
                "Existing and incremental schema mismatch"
            )

        # Validate incremental dataset

        validate_data(
            df_incremental,
            logger,
            incremental=True
        )

        # Combine existing and incremental datasets

        df_combined = pd.concat(
            [df_existing, df_incremental],
            ignore_index=True
        )

        # Sort records by update timestamp

        df_combined = df_combined.sort_values(
            by="updated_at",
            ascending=True,
            kind="stable"
        )

        # Retain latest version of each PR

        df_combined = df_combined.drop_duplicates(
            subset=["pr_number"],
            keep="last"
        )

        # Standardize output order

        df_combined = df_combined.sort_values(
            by="pr_number"
        ).reset_index(drop=True)

        # Identify newly inserted records

        inserted_count = (
            ~df_incremental["pr_number"].isin(
                df_existing["pr_number"]
            )
        ).sum()

        logger.info(
            f"Existing records: {len(df_existing)}"
        )

        logger.info(
            f"Incoming records: {len(df_incremental)}"
        )

        logger.info(
            f"New PRs inserted: {inserted_count}"
        )

        logger.info(
            f"Final consolidated records: "
            f"{len(df_combined)}"
        )

        # Validate final consolidated dataset

        validate_data(
            df_combined,
            logger,
            incremental=True
        )

        logger.info(
            "Incremental UPSERT completed successfully"
        )

        return df_combined

    except Exception:

        logger.exception("Incremental UPSERT failed")

        raise

# --------------------------------------------------
# 7. Historical reconciliation
# --------------------------------------------------

def reconcile_historical_data(
    df_existing,
    headers,
    logger
):

    logger.info("Starting historical reconciliation")

    try:

        # Capture reconciliation boundary

        reconciliation_time = datetime.now(
            timezone.utc
        )

        reconciliation_end_date = (
            reconciliation_time.date()
            + timedelta(days=1)
        ).isoformat()

        # Extract PRs in all states

        all_records = fetch_historical_prs(
            API_URL,
            headers,
            START_DATE,
            reconciliation_end_date,
            logger,
            state="all"
        )

        # Exclude records updated at or after
        # the reconciliation boundary

        all_records = [
            record
            for record in all_records
            if parse_watermark(record["updated_at"])
            < reconciliation_time
        ]

        if not all_records:

            raise ValueError(
                "Reconciliation returned no eligible records"
            )

        # Transform extracted records

        df_transformed = transform_data(
            all_records,
            logger
        )

        # Separate invalid records

        df_valid, df_quarantine = (
            quarantine_invalid_records(
                df_transformed,
                logger
            )
        )

        # Validate accepted records

        validate_data(
            df_valid,
            logger,
            incremental=True
        )

        # Merge with existing operational dataset

        df_reconciled = upsert_data(
            df_existing,
            df_valid,
            logger
        )

        # Calculate newly discovered records

        new_records = (
            len(df_reconciled) - len(df_existing)
        )

        logger.info(
            f"Existing records: {len(df_existing)}"
        )

        logger.info(
            f"Reconciliation records: {len(all_records)}"
        )

        logger.info(
            f"New PRs discovered: {new_records}"
        )

        logger.info(
            f"Final reconciled records: "
            f"{len(df_reconciled)}"
        )

        logger.info(
            "Historical reconciliation completed successfully"
        )

        return (
            all_records,
            df_reconciled,
            df_quarantine,
            reconciliation_time
        )

    except Exception:

        logger.exception(
            "Historical reconciliation failed"
        )

        raise

# --------------------------------------------------
# 8. Incremental data storage
# --------------------------------------------------

def save_incremental_data(
    all_records,
    df_consolidated,
    df_quarantine,
    logger
):

    logger.info("Starting incremental data storage")

    try:

        # Create required directories

        INCREMENTAL_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        PROCESSED_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save incoming raw records

        write_json_atomic(
            all_records,
            INCREMENTAL_RAW_FILE_PATH
        )

        logger.info(
            f"Incremental raw data saved: "
            f"{INCREMENTAL_RAW_FILE_PATH}"
        )

        # Save consolidated operational dataset

        write_parquet_atomic(
            df_consolidated,
            PROCESSED_FILE_PATH
        )

        logger.info(
            f"Consolidated dataset saved: "
            f"{PROCESSED_FILE_PATH}"
        )

        # Save incremental quarantine dataset

        write_parquet_atomic(
            df_quarantine,
            INCREMENTAL_QUARANTINE_FILE_PATH
        )

        logger.info(
            f"Incremental quarantine data saved: "
            f"{INCREMENTAL_QUARANTINE_FILE_PATH}"
        )

        logger.info(
            f"Incoming records: {len(all_records)}"
        )

        logger.info(
            f"Consolidated records: "
            f"{len(df_consolidated)}"
        )

        logger.info(
            f"Quarantined records: "
            f"{len(df_quarantine)}"
        )

        logger.info(
            "Incremental data storage completed successfully"
        )

    except Exception:

        logger.exception(
            "Incremental data storage failed"
        )

        raise

# --------------------------------------------------
# 9. Incremental metadata generation
# --------------------------------------------------

def save_incremental_metadata(
    all_records,
    df_existing,
    df_consolidated,
    df_quarantine,
    extraction_start_time,
    extraction_end_time,
    execution_start_time,
    logger,
    load_type="incremental"
):

    logger.info("Starting incremental metadata generation")

    try:

        execution_end_time = datetime.now(timezone.utc)

        execution_duration = (
            execution_end_time - execution_start_time
        ).total_seconds()

        # Calculate record counts

        total_raw_records = len(all_records)

        total_existing_records = len(df_existing)

        total_consolidated_records = len(df_consolidated)

        total_quarantined_records = len(df_quarantine)

        total_unique_incoming = len({
            record["number"]
            for record in all_records
        })

        duplicates_removed = (
            total_raw_records - total_unique_incoming
        )

        total_valid_incoming = (
            total_unique_incoming
            - total_quarantined_records
        )

        inserted_records = (
            total_consolidated_records
            - total_existing_records
        )

        # Calculate data quality percentages

        invalid_percentage = (
            total_quarantined_records
            / total_unique_incoming
            * 100
            if total_unique_incoming > 0
            else 0.0
        )

        acceptance_percentage = (
            total_valid_incoming
            / total_unique_incoming
            * 100
            if total_unique_incoming > 0
            else None
        )

        # Prepare metadata dictionary

        metadata = {

            "source": "GitHub API",

            "load_type": load_type,

            "extraction_start_time":
                extraction_start_time.isoformat(),

            "extraction_end_time":
                extraction_end_time.isoformat(),

            "execution_start_time":
                execution_start_time.isoformat(),

            "execution_end_time":
                execution_end_time.isoformat(),

            "execution_duration_seconds":
                round(execution_duration, 2),

            "lookback_days":
                LOOKBACK_DAYS,

            "total_raw_records":
                total_raw_records,

            "total_unique_incoming_records":
                total_unique_incoming,

            "duplicates_removed":
                duplicates_removed,

            "total_valid_incoming_records":
                total_valid_incoming,

            "total_quarantined_records":
                total_quarantined_records,

            "total_existing_records":
                total_existing_records,

            "new_records_inserted":
                inserted_records,

            "total_consolidated_records":
                total_consolidated_records,

            "invalid_record_percentage":
                round(invalid_percentage, 4),

            "data_quality_percentage": (
                round(acceptance_percentage, 4)
                if acceptance_percentage is not None
                else None
            ),

            "quality_threshold_percentage":
                MAX_INVALID_RECORD_PERCENTAGE,

            "total_open_prs":
                int(
                    (df_consolidated["state"] == "open").sum()
                ),

            "total_closed_prs":
                int(
                    (df_consolidated["state"] == "closed").sum()
                ),

            "total_merged_prs":
                int(
                    df_consolidated["merged_at"].notna().sum()
                ),

            "processed_file_size_bytes":
                PROCESSED_FILE_PATH.stat().st_size,

            "candidate_watermark":
                extraction_end_time.isoformat(),

            "data_storage_status": "success"
        }

        # Create metadata directory

        INCREMENTAL_METADATA_FILE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save metadata safely

        write_json_atomic(
            metadata,
            INCREMENTAL_METADATA_FILE_PATH
        )

        logger.info(
            f"Incremental metadata saved: "
            f"{INCREMENTAL_METADATA_FILE_PATH}"
        )

        logger.info(
            "Incremental metadata generation completed"
        )

        return metadata

    except Exception:

        logger.exception(
            "Incremental metadata generation failed"
        )

        raise

# --------------------------------------------------
# 10. Incremental pipeline orchestration
# --------------------------------------------------

def main(mode="incremental"):

    logger = setup_logging()

    execution_start_time = datetime.now(timezone.utc)

    logger.info("=" * 60)

    logger.info("Incremental ingestion pipeline started")

    logger.info(f"Execution mode: {mode}")

    logger.info("=" * 60)

    try:

        # Step 1: Validate execution mode

        if mode not in ("incremental", "reconcile"):

            raise ValueError(
                f"Invalid execution mode: {mode}"
            )

        # Step 2: Validate configuration

        validate_config(logger)

        # Step 3: Prepare API headers

        headers = {
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json"
        }

        # Step 4: Load existing operational dataset

        if not PROCESSED_FILE_PATH.exists():

            raise FileNotFoundError(
                "Existing operational dataset is unavailable"
            )

        df_existing = pd.read_parquet(
            PROCESSED_FILE_PATH
        )

        validate_data(
            df_existing,
            logger,
            incremental=True
        )

        logger.info(
            f"Existing records loaded: {len(df_existing)}"
        )

        # Step 5: Load previous watermark

        previous_watermark = load_watermark(logger)

        # Step 6: Execute selected ingestion mode

        if mode == "reconcile":

            extraction_start_time = parse_watermark(
                f"{START_DATE}T00:00:00+00:00"
            )

            (
                all_records,
                df_consolidated,
                df_quarantine,
                extraction_end_time
            ) = reconcile_historical_data(
                df_existing,
                headers,
                logger
            )

        else:

            # Calculate incremental extraction window

            (
                extraction_start_time,
                extraction_end_time
            ) = get_extraction_window(
                previous_watermark,
                logger
            )

            # Extract new and modified PRs

            all_records = fetch_incremental_prs(
                API_URL,
                headers,
                extraction_start_time,
                extraction_end_time,
                logger
            )

            if all_records:

                # Transform incoming records

                df_transformed = transform_data(
                    all_records,
                    logger
                )

                # Quarantine invalid records

                df_valid, df_quarantine = (
                    quarantine_invalid_records(
                        df_transformed,
                        logger
                    )
                )

                # Validate accepted records

                validate_data(
                    df_valid,
                    logger,
                    incremental=True
                )

                # Merge with existing dataset

                df_consolidated = upsert_data(
                    df_existing,
                    df_valid,
                    logger
                )

            else:

                logger.info(
                    "No new or modified PRs identified"
                )

                df_consolidated = df_existing.copy()

                df_quarantine = (
                    df_existing.iloc[0:0].copy()
                )

                df_quarantine["rejection_reason"] = (
                    pd.Series(dtype="str")
                )

        # Step 7: Validate candidate watermark

        if extraction_end_time < previous_watermark:

            raise ValueError(
                "Candidate watermark cannot move backwards"
            )

        # Step 8: Validate final consolidated dataset

        validate_data(
            df_consolidated,
            logger,
            incremental=True
        )

        # Step 9: Save incremental datasets

        save_incremental_data(
            all_records,
            df_consolidated,
            df_quarantine,
            logger
        )

        # Step 10: Save incremental metadata

        metadata = save_incremental_metadata(
            all_records,
            df_existing,
            df_consolidated,
            df_quarantine,
            extraction_start_time,
            extraction_end_time,
            execution_start_time,
            logger,
            load_type=mode
        )

        # Step 11: Advance watermark

        save_watermark(
            extraction_end_time,
            logger
        )

        logger.info("=" * 60)

        logger.info(
            "Incremental ingestion completed successfully"
        )

        logger.info("=" * 60)

        return metadata

    except Exception:

        logger.exception(
            "Incremental ingestion pipeline failed"
        )

        raise

# --------------------------------------------------
# 11. Command-line execution
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Incremental PR ingestion pipeline"
    )

    parser.add_argument(
        "--mode",
        choices=["incremental", "reconcile"],
        required=True,
        help="Select incremental ingestion mode"
    )

    args = parser.parse_args()

    main(mode=args.mode)