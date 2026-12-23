from src.core.config import (
    APP_NAME,
    APP_VERSION,
    MAX_UPLOAD_SIZE_MB,
    SUPPORTED_FILE_TYPES,
)


def test_app_configuration():
    assert APP_NAME == "Data Analysis Studio"
    assert APP_VERSION == "1.0.0"


def test_upload_configuration():
    assert MAX_UPLOAD_SIZE_MB > 0
    assert "csv" in SUPPORTED_FILE_TYPES
    assert "xlsx" in SUPPORTED_FILE_TYPES
