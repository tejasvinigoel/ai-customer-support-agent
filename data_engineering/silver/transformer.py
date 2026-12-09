"""
Silver Layer Transformer

Transforms bronze data into clean, validated silver layer with:
- Deduplication
- Null handling
- Schema validation
- Type casting
- Timestamp normalization
- Data reconciliation
- Invalid record quarantine
"""

import hashlib
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_engineering.bronze import BronzeIngestion
from data_engineering.silver.quality import DataQualityChecker, QualityReport


@dataclass
class SilverTable:
    """Represents a table in the silver layer."""
    table_name: str
    schema: pa.Schema
    partition_columns: list[str]
    location: str
    record_count: int
    quality_report: QualityReport
    last_updated: str


class SilverTransformer:
    """
    Transforms bronze data to silver layer with comprehensive cleaning and validation.
    """

    def __init__(
        self,
        bronze_path: str | Path,
        silver_path: str | Path,
        quarantine_path: str | Path,
    ):
        self.bronze_path = Path(bronze_path)
        self.silver_path = Path(silver_path)
        self.silver_path.mkdir(parents=True, exist_ok=True)
        
        self.bronze = BronzeIngestion(bronze_path)
        self.quality_checker = DataQualityChecker(quarantine_path)
        self._setup_table_configs()

    def _setup_table_configs(self) -> None:
        """Define table-specific transformation configurations."""
        self.table_configs = {
            "customers": {
                "primary_key": "customer_id",
                "critical_columns": ["customer_id", "name", "email", "tier", "account_type"],
                "expected_enums": {
                    "tier": ["standard", "gold", "platinum"],
                    "account_type": ["checking", "savings", "business"],
                    "currency": ["USD", "EUR", "GBP"],
                    "kyc_status": ["verified", "pending", "failed"],
                    "risk_score": None,  # continuous
                },
                "date_columns": ["date_of_birth", "created_at"],
                "numeric_columns": ["balance_cents", "risk_score"],
                "partition_columns": ["tier"],
            },
            "accounts": {
                "primary_key": "account_id",
                "critical_columns": ["account_id", "customer_id", "account_type", "status"],
                "expected_enums": {
                    "account_type": ["checking", "savings", "business"],
                    "status": ["active", "closed", "frozen"],
                    "currency": ["USD", "EUR", "GBP"],
                },
                "date_columns": ["opened_at", "closed_at"],
                "numeric_columns": ["balance_cents"],
                "partition_columns": ["account_type", "status"],
                "foreign_keys": {"customer_id": "customers"},
            },
            "cards": {
                "primary_key": "card_id",
                "critical_columns": ["card_id", "customer_id", "account_id", "last4", "status"],
                "expected_enums": {
                    "card_type": ["debit", "credit"],
                    "card_network": ["visa", "mastercard", "amex", "discover"],
                    "status": ["active", "blocked", "expired", "lost"],
                },
                "date_columns": ["issued_at", "expires_at"],
                "numeric_columns": [],
                "partition_columns": ["card_type", "status"],
                "foreign_keys": {"customer_id": "customers", "account_id": "accounts"},
            },
            "merchants": {
                "primary_key": "merchant_id",
                "critical_columns": ["merchant_id", "name", "category", "mcc_code"],
                "expected_enums": {
                    "category": ["retail", "food_dining", "groceries", "transportation", 
                                "travel", "entertainment", "healthcare", "utilities", 
                                "financial", "education"],
                    "risk_level": ["low", "medium", "high"],
                },
                "date_columns": ["created_at"],
                "numeric_columns": [],
                "partition_columns": ["category", "risk_level"],
            },
            "transactions": {
                "primary_key": "transaction_id",
                "critical_columns": ["transaction_id", "customer_id", "account_id", "merchant_id",
                                   "transaction_amount_cents", "currency", "transaction_status"],
                "expected_enums": {
                    "merchant_category": ["retail", "food_dining", "groceries", "transportation",
                                        "travel", "entertainment", "healthcare", "utilities",
                                        "financial", "education"],
                    "payment_method": ["card_present", "card_not_present", "contactless", "online"],
                    "transaction_status": ["settled", "pending", "failed", "refunded", 
                                         "refund_pending", "disputed"],
                    "currency": ["USD", "EUR", "GBP"],
                },
                "date_columns": ["transaction_timestamp"],
                "numeric_columns": ["transaction_amount_cents", "fraud_score"],
                "partition_columns": ["transaction_status", "merchant_category"],
                "foreign_keys": {"customer_id": "customers", "account_id": "accounts", 
                               "merchant_id": "merchants"},
            },
            "support_tickets": {
                "primary_key": "ticket_id",
                "critical_columns": ["ticket_id", "customer_id", "category", "priority", "status"],
                "expected_enums": {
                    "category": ["billing", "fraud", "technical", "account", "general"],
                    "priority": ["low", "medium", "high", "critical"],
                    "status": ["open", "in_progress", "resolved", "closed", "escalated"],
                },
                "date_columns": ["created_at", "updated_at", "resolved_at"],
                "numeric_columns": ["satisfaction_score"],
                "partition_columns": ["category", "status"],
                "foreign_keys": {"customer_id": "customers"},
            },
            "payment_events": {
                "primary_key": "event_id",
                "critical_columns": ["event_id", "transaction_id", "event_type", "status"],
                "expected_enums": {
                    "event_type": ["authorization", "capture", "refund", "chargeback", "retry"],
                    "status": ["success", "failed", "pending"],
                    "processor": ["stripe", "adyen", "worldpay", "internal", "visa", "mastercard"],
                },
                "date_columns": ["event_timestamp"],
                "numeric_columns": ["amount_cents"],
                "partition_columns": ["event_type", "status"],
                "foreign_keys": {"transaction_id": "transactions"},
            },
        }

    def transform_table(
        self,
        table_name: str,
        bronze_df: pd.DataFrame | None = None,
        source_record_count: int | None = None,
    ) -> SilverTable:
        """
        Transform a single table from bronze to silver.
        
        Args:
            table_name: Name of the table to transform
            bronze_df: Optional DataFrame (if not provided, reads from bronze)
            source_record_count: Expected record count for reconciliation
        
        Returns:
            SilverTable with transformation results
        """
        config = self.table_configs.get(table_name, {})
        
        # Read from bronze if not provided
        if bronze_df is None:
            try:
                bronze_df = self.bronze.read_table(table_name)
            except FileNotFoundError:
                raise FileNotFoundError(f"No bronze data found for table: {table_name}")
        
        original_count = len(bronze_df)
        
        # Apply transformations
        silver_df = self._apply_transformations(bronze_df, table_name, config)
        
        # Run quality checks
        foreign_key_dfs = {}
        if config.get("foreign_keys"):
            for fk_col, ref_table in config["foreign_keys"].items():
                try:
                    ref_df = self.read_silver_table(ref_table)
                    foreign_key_dfs[fk_col] = ref_df
                except FileNotFoundError:
                    pass  # Reference table not yet built
        
        quality_report = self.quality_checker.run_checks(
            silver_df,
            table_name,
            primary_key=config.get("primary_key"),
            foreign_keys=foreign_key_dfs if foreign_key_dfs else None,
            expected_enums=config.get("expected_enums"),
            critical_columns=config.get("critical_columns"),
            source_record_count=source_record_count or original_count,
        )
        
        # Write to silver layer
        target_dir = self.silver_path / table_name
        target_dir.mkdir(parents=True, exist_ok=True)
        
        partition_cols = config.get("partition_columns", [])
        if partition_cols:
            # Validate partition columns exist
            for col in partition_cols:
                if col not in silver_df.columns:
                    partition_cols = []
                    break
        
        table = pa.Table.from_pandas(silver_df)
        if partition_cols:
            pq.write_to_dataset(
                table,
                root_path=str(target_dir),
                partition_cols=partition_cols,
                existing_data_behavior="overwrite_or_ignore",
            )
        else:
            output_file = target_dir / f"{table_name}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.parquet"
            pq.write_table(table, str(output_file))
        
        return SilverTable(
            table_name=table_name,
            schema=table.schema,
            partition_columns=partition_cols,
            location=str(target_dir),
            record_count=len(silver_df),
            quality_report=quality_report,
            last_updated=datetime.now(UTC).isoformat(),
        )

    def _apply_transformations(
        self,
        df: pd.DataFrame,
        table_name: str,
        config: dict[str, Any],
    ) -> pd.DataFrame:
        """Apply all transformations to a DataFrame."""
        df = df.copy()
        
        # 1. Deduplication
        pk = config.get("primary_key")
        if pk and pk in df.columns:
            df = df.drop_duplicates(subset=[pk], keep="first")
        
        # Also drop full row duplicates
        df = df.drop_duplicates()
        
        # 2. Type casting
        df = self._cast_types(df, config)
        
        # 3. Timestamp normalization
        df = self._normalize_timestamps(df, config.get("date_columns", []))
        
        # 4. Null handling
        df = self._handle_nulls(df, config)
        
        # 5. Value normalization
        df = self._normalize_values(df, config)
        
        # 6. Schema validation - ensure all expected columns exist
        df = self._ensure_schema(df, config)
        
        return df

    def _cast_types(self, df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
        """Cast columns to appropriate types."""
        # Numeric columns
        for col in config.get("numeric_columns", []):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        # Date columns
        for col in config.get("date_columns", []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
        
        # String columns - ensure string type
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].astype("string")
        
        return df

    def _normalize_timestamps(self, df: pd.DataFrame, date_columns: list[str]) -> pd.DataFrame:
        """Normalize timestamps to UTC ISO format strings."""
        for col in date_columns:
            if col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]):
                # Convert to UTC and format as ISO string
                df[col] = df[col].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        return df

    def _handle_nulls(self, df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
        """Handle null values based on column type and criticality."""
        critical = config.get("critical_columns", [])
        
        for col in df.columns:
            null_count = df[col].isna().sum()
            if null_count == 0:
                continue
            
            if col in critical:
                # For critical columns, we can't fill - these will be caught by quality checks
                pass
            elif pd.api.types.is_numeric_dtype(df[col]):
                # Fill numeric with median
                df[col] = df[col].fillna(df[col].median())
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                # Fill dates with min date
                df[col] = df[col].fillna(df[col].min())
            else:
                # Fill strings with "unknown"
                df[col] = df[col].fillna("unknown")
        
        return df

    def _normalize_values(self, df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
        """Normalize categorical values."""
        expected_enums = config.get("expected_enums", {})
        
        for col, valid_values in expected_enums.items():
            if col in df.columns and valid_values is not None:
                # Normalize case and strip whitespace
                df[col] = df[col].astype("string").str.strip().str.lower()
                # Map invalid values to "unknown"
                invalid_mask = ~df[col].isin(valid_values) & df[col].notna()
                if invalid_mask.any():
                    df.loc[invalid_mask, col] = "unknown"
        
        # Normalize email
        for col in df.columns:
            if "email" in col.lower():
                df[col] = df[col].astype("string").str.strip().str.lower()
        
        # Normalize currency
        for col in df.columns:
            if "currency" in col.lower():
                df[col] = df[col].astype("string").str.strip().str.upper()
        
        return df

    def _ensure_schema(self, df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
        """Ensure DataFrame has expected schema."""
        # This is a placeholder - in practice you'd validate against a schema registry
        return df

    def transform_all(self, bronze_data: dict[str, pd.DataFrame] | None = None) -> dict[str, SilverTable]:
        """
        Transform all tables from bronze to silver.
        
        Args:
            bronze_data: Optional dict of table_name -> DataFrame
        
        Returns:
            Dict of table_name -> SilverTable
        """
        results = {}
        
        # Transform in dependency order
        table_order = [
            "customers",
            "merchants",
            "accounts",
            "cards",
            "transactions",
            "support_tickets",
            "payment_events",
        ]
        
        for table_name in table_order:
            if table_name not in self.table_configs:
                continue
            
            print(f"Transforming {table_name}...")
            
            bronze_df = None
            if bronze_data and table_name in bronze_data:
                bronze_df = bronze_data[table_name]
            
            try:
                silver_table = self.transform_table(table_name, bronze_df)
                results[table_name] = silver_table
                print(f"  ✓ {table_name}: {silver_table.record_count} records, "
                      f"quality: {silver_table.quality_report.overall_status.value}")
            except Exception as e:
                print(f"  ✗ {table_name}: Failed - {e}")
                # Create failed result
                results[table_name] = SilverTable(
                    table_name=table_name,
                    schema=pa.schema([]),
                    partition_columns=[],
                    location="",
                    record_count=0,
                    quality_report=None,
                    last_updated=datetime.now(UTC).isoformat(),
                )
        
        # Retry failed tables that have foreign key dependencies
        # (e.g., if customers failed but accounts needs it)
        for table_name in table_order:
            if table_name in results and results[table_name].record_count == 0:
                print(f"Retrying {table_name}...")
                try:
                    silver_table = self.transform_table(table_name)
                    results[table_name] = silver_table
                    print(f"  ✓ {table_name} (retry): {silver_table.record_count} records")
                except Exception as e:
                    print(f"  ✗ {table_name} (retry): Failed - {e}")
        
        return results

    def read_silver_table(self, table_name: str, filters: list | None = None) -> pd.DataFrame:
        """Read a silver table as DataFrame."""
        table_path = self.silver_path / table_name
        if not table_path.exists():
            raise FileNotFoundError(f"Silver table not found: {table_name}")
        
        dataset = pq.ParquetDataset(str(table_path), filters=filters)
        return dataset.read().to_pandas()

    def get_silver_schema(self, table_name: str) -> pa.Schema:
        """Get the schema of a silver table."""
        table_path = self.silver_path / table_name
        if not table_path.exists():
            raise FileNotFoundError(f"Silver table not found: {table_name}")
        
        parquet_files = list(table_path.rglob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found in {table_path}")
        
        return pq.read_schema(str(parquet_files[0]))


def create_silver_transformer(
    bronze_path: str | Path,
    silver_path: str | Path,
    quarantine_path: str | Path,
) -> SilverTransformer:
    """Factory function to create SilverTransformer instance."""
    return SilverTransformer(bronze_path, silver_path, quarantine_path)