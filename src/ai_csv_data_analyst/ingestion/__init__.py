"""CSV ingestion subsystem using Pandas with deterministic diagnostics."""

from ai_csv_data_analyst.ingestion.csv_loader import (
    IngestionResult,
    IngestionStatus,
    ingest_csv,
)
from ai_csv_data_analyst.ingestion.delimiter_detector import detect_delimiter
from ai_csv_data_analyst.ingestion.encoding_detector import detect_encoding
from ai_csv_data_analyst.ingestion.ingestion_validator import validate_ingestion

__all__ = [
    "IngestionResult",
    "IngestionStatus",
    "ingest_csv",
    "detect_delimiter",
    "detect_encoding",
    "validate_ingestion",
]
