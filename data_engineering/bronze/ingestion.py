"""
Bronze Layer Ingestion

Raw data ingestion with schema validation, metadata tracking, and immutable storage.
"""

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class IngestionMetadata:
    """Metadata for an ingestion run."""
    ingestion_id: str
    source_name: str
    source_path: str
    file_format: str
    record_count: int
    file_size_bytes: int
    checksum: str
    schema_hash: str
    ingested_at: str
    ingestion_status: str  # success, partial, failed
    error_message: str | None = None
    partition_columns: list[str] = field(default_factory=list)


@dataclass
class BronzeTable:
    """Represents a table in the bronze layer."""
    table_name: str
    schema: pa.Schema
    partition_columns: list[str]
    location: str
    metadata: IngestionMetadata


class BronzeIngestion:
    """
    Handles ingestion of raw data into the bronze layer.
    
    Features:
    - Schema validation and evolution tracking
    - Immutable raw file storage
    - Ingestion metadata and lineage
    - Checksum verification
    - Partitioning support
    """

    def __init__(self, bronze_path: str | Path):
        self.bronze_path = Path(bronze_path)
        self.bronze_path.mkdir(parents=True, exist_ok=True)
        self._metadata_file = self.bronze_path / "_metadata" / "ingestion_log.jsonl"
        self._metadata_file.parent.mkdir(parents=True, exist_ok=True)

    def _compute_checksum(self, file_path: Path) -> str:
        """Compute SHA256 checksum of a file."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _compute_schema_hash(self, schema: pa.Schema) -> str:
        """Compute hash of schema for change detection."""
        schema_str = str(schema)
        return hashlib.sha256(schema_str.encode()).hexdigest()[:16]

    def _write_metadata(self, metadata: IngestionMetadata) -> None:
        """Append ingestion metadata to log."""
        with open(self._metadata_file, "a") as f:
            f.write(json.dumps(metadata.__dict__, default=str) + "\n")

    def ingest_file(
        self,
        source_path: str | Path,
        table_name: str,
        partition_columns: list[str] | None = None,
        file_format: str = "parquet",
    ) -> BronzeTable:
        """
        Ingest a single file into the bronze layer.
        
        Args:
            source_path: Path to source file
            table_name: Name of the bronze table
            partition_columns: Columns to partition by
            file_format: Source file format (parquet, csv, json)
        
        Returns:
            BronzeTable with metadata
        """
        source_path = Path(source_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")
        
        ingestion_id = f"ing_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(str(source_path).encode()).hexdigest()[:8]}"
        
        # Read source file
        if file_format == "parquet":
            df = pd.read_parquet(source_path)
        elif file_format == "csv":
            df = pd.read_csv(source_path)
        elif file_format == "json":
            df = pd.read_json(source_path, lines=True)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        
        # Convert to PyArrow table for schema handling
        table = pa.Table.from_pandas(df)
        schema = table.schema
        schema_hash = self._compute_schema_hash(schema)
        
        # Compute checksum
        checksum = self._compute_checksum(source_path)
        
        # Determine target location
        target_dir = self.bronze_path / table_name
        target_dir.mkdir(parents=True, exist_ok=True)
        
        # Partition if specified
        if partition_columns:
            # Validate partition columns exist
            for col in partition_columns:
                if col not in df.columns:
                    raise ValueError(f"Partition column '{col}' not found in data")
            
            # Write partitioned
            pq.write_to_dataset(
                table,
                root_path=str(target_dir),
                partition_cols=partition_columns,
                existing_data_behavior="overwrite_or_ignore",
            )
        else:
            # Write as single file
            target_file = target_dir / f"{ingestion_id}.parquet"
            pq.write_table(table, str(target_file))
        
        # Create metadata
        metadata = IngestionMetadata(
            ingestion_id=ingestion_id,
            source_name=source_path.name,
            source_path=str(source_path),
            file_format=file_format,
            record_count=len(df),
            file_size_bytes=source_path.stat().st_size,
            checksum=checksum,
            schema_hash=schema_hash,
            ingested_at=datetime.now(UTC).isoformat(),
            ingestion_status="success",
            partition_columns=partition_columns or [],
        )
        
        self._write_metadata(metadata)
        
        return BronzeTable(
            table_name=table_name,
            schema=schema,
            partition_columns=partition_columns or [],
            location=str(target_dir),
            metadata=metadata,
        )

    def ingest_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
        partition_columns: list[str] | None = None,
        source_name: str = "dataframe",
    ) -> BronzeTable:
        """
        Ingest a pandas DataFrame directly into the bronze layer.
        
        Args:
            df: DataFrame to ingest
            table_name: Name of the bronze table
            partition_columns: Columns to partition by
            source_name: Identifier for the source
        
        Returns:
            BronzeTable with metadata
        """
        ingestion_id = f"ing_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(source_name.encode()).hexdigest()[:8]}"
        
        table = pa.Table.from_pandas(df)
        schema = table.schema
        schema_hash = self._compute_schema_hash(schema)
        
        # Compute checksum from DataFrame content
        content_hash = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values).hexdigest()
        
        target_dir = self.bronze_path / table_name
        target_dir.mkdir(parents=True, exist_ok=True)
        
        if partition_columns:
            for col in partition_columns:
                if col not in df.columns:
                    raise ValueError(f"Partition column '{col}' not found in data")
            
            pq.write_to_dataset(
                table,
                root_path=str(target_dir),
                partition_cols=partition_columns,
                existing_data_behavior="overwrite_or_ignore",
            )
        else:
            target_file = target_dir / f"{ingestion_id}.parquet"
            pq.write_table(table, str(target_file))
        
        metadata = IngestionMetadata(
            ingestion_id=ingestion_id,
            source_name=source_name,
            source_path="memory",
            file_format="parquet",
            record_count=len(df),
            file_size_bytes=df.memory_usage(deep=True).sum(),
            checksum=content_hash,
            schema_hash=schema_hash,
            ingested_at=datetime.now(UTC).isoformat(),
            ingestion_status="success",
            partition_columns=partition_columns or [],
        )
        
        self._write_metadata(metadata)
        
        return BronzeTable(
            table_name=table_name,
            schema=schema,
            partition_columns=partition_columns or [],
            location=str(target_dir),
            metadata=metadata,
        )

    def read_table(self, table_name: str, filters: list | None = None) -> pd.DataFrame:
        """
        Read a bronze table as DataFrame.
        
        Args:
            table_name: Name of the table
            filters: Optional partition filters for partitioned tables
        
        Returns:
            DataFrame with table data
        """
        table_path = self.bronze_path / table_name
        # Check for partitioned directory first
        if table_path.is_dir():
            parquet_files = list(table_path.rglob("*.parquet"))
            if parquet_files:
                dataset = pq.ParquetDataset(str(table_path), filters=filters)
                return dataset.read().to_pandas()
        
        # Check for flat parquet file
        flat_file = self.bronze_path / f"{table_name}.parquet"
        if flat_file.exists():
            return pd.read_parquet(flat_file)
        
        raise FileNotFoundError(f"Bronze table not found: {table_name}")

    def get_table_schema(self, table_name: str) -> pa.Schema:
        """Get the schema of a bronze table."""
        table_path = self.bronze_path / table_name
        if not table_path.exists():
            raise FileNotFoundError(f"Bronze table not found: {table_name}")
        
        # Read schema from first parquet file
        parquet_files = list(table_path.rglob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found in {table_path}")
        
        return pq.read_schema(str(parquet_files[0]))

    def get_ingestion_history(self, table_name: str | None = None) -> list[IngestionMetadata]:
        """Get ingestion history, optionally filtered by table."""
        if not self._metadata_file.exists():
            return []
        
        history = []
        with open(self._metadata_file) as f:
            for line in f:
                metadata = json.loads(line)
                if table_name is None or metadata.get("source_name", "").startswith(table_name):
                    history.append(IngestionMetadata(**metadata))
        
        return history

    def verify_checksum(self, table_name: str) -> bool:
        """Verify checksums of all files in a table."""
        table_path = self.bronze_path / table_name
        if not table_path.exists():
            return False
        
        history = self.get_ingestion_history(table_name)
        for metadata in history:
            if metadata.source_path != "memory":
                source_path = Path(metadata.source_path)
                if source_path.exists():
                    current_checksum = self._compute_checksum(source_path)
                    if current_checksum != metadata.checksum:
                        return False
        return True


def create_bronze_ingestion(bronze_path: str | Path) -> BronzeIngestion:
    """Factory function to create BronzeIngestion instance."""
    return BronzeIngestion(bronze_path)