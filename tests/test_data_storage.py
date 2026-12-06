import json
import logging
import pandas as pd
import pytest

from unittest.mock import patch

from src.data_ingestion import (
    save_data,
    write_json_atomic,
    write_parquet_atomic
)


logger = logging.getLogger(__name__)

# Test 1: Temporary JSON file creation

def test_temporary_file_creation(tmp_path):

    file_path = tmp_path / "sample.json"

    sample_data = [
        {"pr_number": 101},
        {"pr_number": 102}
    ]

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(sample_data, file)

    assert file_path.exists()

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        loaded_data = json.load(file)

    assert loaded_data == sample_data

    print("Temporary directory:", tmp_path)

    print("Saved file:", file_path)

# Fixture 1: Sample datasets

@pytest.fixture
def sample_storage_data():

    all_records = [
        {"number": 101, "title": "Fix scheduler"},
        {"number": 102, "title": "Update documentation"},
        {"number": 103, "title": "Fix API issue"}
    ]

    df_valid = pd.DataFrame({
        "pr_number": [101, 102],
        "title": [
            "Fix scheduler",
            "Update documentation"
        ]
    })

    df_quarantine = pd.DataFrame({
        "pr_number": [103],
        "title": ["Fix API issue"],
        "rejection_reason": [
            "Closed before creation"
        ]
    })

    return all_records, df_valid, df_quarantine


# Fixture 2: Temporary storage paths

@pytest.fixture
def temporary_storage_paths(tmp_path):

    raw_dir = tmp_path / "raw"

    processed_dir = tmp_path / "processed"

    quarantine_dir = tmp_path / "quarantine"

    paths = {
        "RAW_DATA_DIR": raw_dir,
        "PROCESSED_DATA_DIR": processed_dir,
        "QUARANTINE_DATA_DIR": quarantine_dir,

        "RAW_FILE_PATH":
            raw_dir / "raw_data.json",

        "PROCESSED_FILE_PATH":
            processed_dir / "processed_data.parquet",

        "QUARANTINE_FILE_PATH":
            quarantine_dir / "quarantine_data.parquet"
    }

    return paths

# Test 2: Save all datasets successfully

def test_save_all_datasets(
    sample_storage_data,
    temporary_storage_paths
):

    all_records, df_valid, df_quarantine = (
        sample_storage_data
    )

    paths = temporary_storage_paths

    with patch.multiple(
        "src.data_ingestion",
        **paths
    ):

        save_data(
            all_records,
            df_valid,
            df_quarantine,
            logger
        )

    # Verify directories

    assert paths["RAW_DATA_DIR"].is_dir()

    assert paths["PROCESSED_DATA_DIR"].is_dir()

    assert paths["QUARANTINE_DATA_DIR"].is_dir()

    # Verify files

    assert paths["RAW_FILE_PATH"].exists()

    assert paths["PROCESSED_FILE_PATH"].exists()

    assert paths["QUARANTINE_FILE_PATH"].exists()

    # Verify raw JSON contents

    with open(
        paths["RAW_FILE_PATH"],
        "r",
        encoding="utf-8"
    ) as file:

        loaded_raw = json.load(file)

    assert loaded_raw == all_records

    # Verify processed Parquet contents

    loaded_valid = pd.read_parquet(
        paths["PROCESSED_FILE_PATH"]
    )

    pd.testing.assert_frame_equal(
        loaded_valid,
        df_valid
    )

    # Verify quarantine Parquet contents

    loaded_quarantine = pd.read_parquet(
        paths["QUARANTINE_FILE_PATH"]
    )

    pd.testing.assert_frame_equal(
        loaded_quarantine,
        df_quarantine
    )

# Test 3: Empty quarantine dataset

def test_empty_quarantine_storage(
    sample_storage_data,
    temporary_storage_paths
):

    all_records, df_valid, df_quarantine = (
        sample_storage_data
    )

    paths = temporary_storage_paths

    with patch.multiple(
        "src.data_ingestion",
        **paths
    ):

        # First execution: Save one rejected record

        save_data(
            all_records,
            df_valid,
            df_quarantine,
            logger
        )

        # Second execution: No rejected records

        empty_quarantine = df_quarantine.iloc[0:0].copy()

        save_data(
            all_records[:2],
            df_valid,
            empty_quarantine,
            logger
        )

    loaded_quarantine = pd.read_parquet(
        paths["QUARANTINE_FILE_PATH"]
    )

    assert loaded_quarantine.empty

    assert list(loaded_quarantine.columns) == (
        list(df_quarantine.columns)
    )

# Test 4: Storage failure handling

def test_storage_failure(
    sample_storage_data,
    temporary_storage_paths
):

    all_records, df_valid, df_quarantine = (
        sample_storage_data
    )

    paths = temporary_storage_paths

    with patch.multiple(
        "src.data_ingestion",
        **paths
    ):

        with patch(
            "src.data_ingestion.write_json_atomic",
            side_effect=PermissionError(
                "Simulated permission denied"
            )
        ):

            with pytest.raises(
                PermissionError,
                match="Simulated permission denied"
            ):

                save_data(
                    all_records,
                    df_valid,
                    df_quarantine,
                    logger
                )

    assert not paths["RAW_FILE_PATH"].exists()

    assert not paths["PROCESSED_FILE_PATH"].exists()

    assert not paths["QUARANTINE_FILE_PATH"].exists()

# Test 5: Successful atomic replacement

def test_atomic_json_replacement(tmp_path):

    file_path = tmp_path / "sample.json"

    original_data = {"records": 100}

    updated_data = {"records": 150}

    write_json_atomic(
        original_data,
        file_path
    )

    write_json_atomic(
        updated_data,
        file_path
    )

    with open(file_path, "r", encoding="utf-8") as file:

        loaded_data = json.load(file)

    assert loaded_data == updated_data

    assert len(list(tmp_path.iterdir())) == 1


# Test 6: Preserve original JSON during failure

def test_atomic_json_failure(tmp_path):

    file_path = tmp_path / "sample.json"

    original_data = {"records": 100}

    write_json_atomic(
        original_data,
        file_path
    )

    with patch(
        "src.data_ingestion.json.dump",
        side_effect=OSError("Simulated write failure")
    ):

        with pytest.raises(
            OSError,
            match="Simulated write failure"
        ):

            write_json_atomic(
                {"records": 150},
                file_path
            )

    with open(file_path, "r", encoding="utf-8") as file:

        loaded_data = json.load(file)

    assert loaded_data == original_data

    assert len(list(tmp_path.iterdir())) == 1


# Test 7: Preserve original Parquet during failure

def test_atomic_parquet_failure(tmp_path):

    file_path = tmp_path / "sample.parquet"

    original_df = pd.DataFrame({
        "pr_number": [101, 102]
    })

    updated_df = pd.DataFrame({
        "pr_number": [101, 102, 103]
    })

    write_parquet_atomic(
        original_df,
        file_path
    )

    with patch.object(
        pd.DataFrame,
        "to_parquet",
        side_effect=OSError("Simulated write failure")
    ):

        with pytest.raises(
            OSError,
            match="Simulated write failure"
        ):

            write_parquet_atomic(
                updated_df,
                file_path
            )

    loaded_df = pd.read_parquet(file_path)

    pd.testing.assert_frame_equal(
        loaded_df,
        original_df
    )

    assert len(list(tmp_path.iterdir())) == 1