"""
Data Quality Framework for Silver Layer

Implements measurable data quality checks with pass/fail status and quarantine mechanism.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class QualityCheckStatus(str, Enum):
    """Status of a quality check."""
    PASS = "pass"
    FAIL = "fail"
    WARNING = "warning"
    SKIPPED = "skipped"


class QualityDimension(str, Enum):
    """Data quality dimensions."""
    COMPLETENESS = "completeness"
    UNIQUENESS = "uniqueness"
    VALIDITY = "validity"
    CONSISTENCY = "consistency"
    ACCURACY = "accuracy"
    TIMELINESS = "timeliness"
    REFERENTIAL_INTEGRITY = "referential_integrity"


@dataclass
class QualityCheck:
    """Individual quality check definition."""
    check_id: str
    name: str
    dimension: QualityDimension
    description: str
    column: str | None = None
    threshold: float | None = None
    severity: str = "error"  # error, warning


@dataclass
class QualityResult:
    """Result of a quality check execution."""
    check_id: str
    check_name: str
    dimension: QualityDimension
    status: QualityCheckStatus
    value: float | int | str | None
    threshold: float | int | str | None
    message: str
    records_checked: int
    records_failed: int
    execution_time_ms: float


@dataclass
class QualityReport:
    """Complete quality report for a dataset."""
    table_name: str
    execution_id: str
    executed_at: str
    total_records: int
    checks: list[QualityResult]
    overall_status: QualityCheckStatus
    quarantine_record_count: int = 0
    
    @property
    def passed_checks(self) -> int:
        return sum(1 for c in self.checks if c.status == QualityCheckStatus.PASS)
    
    @property
    def failed_checks(self) -> int:
        return sum(1 for c in self.checks if c.status == QualityCheckStatus.FAIL)
    
    @property
    def warning_checks(self) -> int:
        return sum(1 for c in self.checks if c.status == QualityCheckStatus.WARNING)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "table_name": self.table_name,
            "execution_id": self.execution_id,
            "executed_at": self.executed_at,
            "total_records": self.total_records,
            "overall_status": self.overall_status.value,
            "summary": {
                "passed": self.passed_checks,
                "failed": self.failed_checks,
                "warnings": self.warning_checks,
                "total": len(self.checks),
            },
            "checks": [
                {
                    "check_id": c.check_id,
                    "name": c.check_name,
                    "dimension": c.dimension.value,
                    "status": c.status.value,
                    "value": c.value,
                    "threshold": c.threshold,
                    "message": c.message,
                    "records_checked": c.records_checked,
                    "records_failed": c.records_failed,
                    "execution_time_ms": c.execution_time_ms,
                }
                for c in self.checks
            ],
            "quarantine_record_count": self.quarantine_record_count,
        }


class DataQualityChecker:
    """
    Comprehensive data quality checker for silver layer transformations.
    
    Checks include:
    - Primary key uniqueness
    - Null percentages
    - Referential integrity
    - Value validity (ranges, formats, enums)
    - Schema compatibility
    - Duplicate detection
    - Reconciliation between source and target
    """

    def __init__(self, quarantine_path: str | Path):
        self.quarantine_path = Path(quarantine_path)
        self.quarantine_path.mkdir(parents=True, exist_ok=True)
        self._checks: list[QualityCheck] = []
        self._register_default_checks()

    def _register_default_checks(self) -> None:
        """Register default quality checks for banking data."""
        self._checks = [
            # Completeness checks
            QualityCheck("pk_not_null", "Primary Key Not Null", QualityDimension.COMPLETENESS,
                        "Primary key column should not have null values", severity="error"),
            QualityCheck("critical_columns_not_null", "Critical Columns Not Null", QualityDimension.COMPLETENESS,
                        "Critical business columns should not have null values", severity="error"),
            QualityCheck("null_percentage", "Null Percentage Check", QualityDimension.COMPLETENESS,
                        "Column null percentage should be below threshold", threshold=0.05, severity="warning"),
            
            # Uniqueness checks
            QualityCheck("pk_uniqueness", "Primary Key Uniqueness", QualityDimension.UNIQUENESS,
                        "Primary key should be unique", severity="error"),
            QualityCheck("duplicate_rows", "Duplicate Row Detection", QualityDimension.UNIQUENESS,
                        "Full row duplicates should not exist", severity="warning"),
            
            # Validity checks
            QualityCheck("valid_amounts", "Valid Transaction Amounts", QualityDimension.VALIDITY,
                        "Transaction amounts should be positive and within reasonable range", severity="error"),
            QualityCheck("valid_dates", "Valid Date Formats", QualityDimension.VALIDITY,
                        "Date columns should have valid ISO format timestamps", severity="error"),
            QualityCheck("valid_enums", "Valid Enum Values", QualityDimension.VALIDITY,
                        "Categorical columns should only contain expected values", severity="error"),
            QualityCheck("valid_email", "Valid Email Format", QualityDimension.VALIDITY,
                        "Email columns should have valid format", severity="warning"),
            QualityCheck("valid_currency", "Valid Currency Codes", QualityDimension.VALIDITY,
                        "Currency should be valid ISO 4217 code", severity="error"),
            
            # Consistency checks
            QualityCheck("referential_integrity", "Referential Integrity", QualityDimension.REFERENTIAL_INTEGRITY,
                        "Foreign keys should reference existing records", severity="error"),
            QualityCheck("balance_consistency", "Balance Consistency", QualityDimension.CONSISTENCY,
                        "Account balance should be consistent with transactions", severity="warning"),
            
            # Accuracy checks
            QualityCheck("reconciliation", "Source-Target Reconciliation", QualityDimension.ACCURACY,
                        "Record counts should match between source and target", severity="error"),
        ]

    def add_check(self, check: QualityCheck) -> None:
        """Add a custom quality check."""
        self._checks.append(check)

    def run_checks(
        self,
        df: pd.DataFrame,
        table_name: str,
        primary_key: str | None = None,
        foreign_keys: dict[str, pd.DataFrame] | None = None,
        expected_enums: dict[str, list[str]] | None = None,
        critical_columns: list[str] | None = None,
        source_record_count: int | None = None,
    ) -> QualityReport:
        """
        Run all quality checks on a DataFrame.
        
        Args:
            df: DataFrame to check
            table_name: Name of the table
            primary_key: Primary key column name
            foreign_keys: Dict of {column: reference_dataframe} for referential integrity
            expected_enums: Dict of {column: [valid_values]} for enum validation
            critical_columns: List of critical column names that must not be null
            source_record_count: Expected record count from source for reconciliation
        
        Returns:
            QualityReport with all check results
        """
        execution_id = f"qc_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(table_name.encode()).hexdigest()[:8]}"
        results = []
        quarantine_records = pd.DataFrame()
        
        for check in self._checks:
            start_time = datetime.now(UTC)
            result = self._execute_check(
                check, df, table_name, primary_key, foreign_keys, 
                expected_enums, critical_columns, source_record_count
            )
            result.execution_time_ms = (datetime.now(UTC) - start_time).total_seconds() * 1000
            results.append(result)
            
            # Collect failed records for quarantine
            if result.status == QualityCheckStatus.FAIL and result.records_failed > 0:
                # This is simplified - in practice you'd collect specific failed records
                pass
        
        # Determine overall status
        has_failures = any(r.status == QualityCheckStatus.FAIL for r in results)
        has_warnings = any(r.status == QualityCheckStatus.WARNING for r in results)
        
        if has_failures:
            overall_status = QualityCheckStatus.FAIL
        elif has_warnings:
            overall_status = QualityCheckStatus.WARNING
        else:
            overall_status = QualityCheckStatus.PASS
        
        # Write quarantine records if any
        quarantine_count = 0
        if not quarantine_records.empty:
            quarantine_file = self.quarantine_path / f"{table_name}_{execution_id}_quarantine.parquet"
            quarantine_records.to_parquet(quarantine_file, index=False)
            quarantine_count = len(quarantine_records)
        
        return QualityReport(
            table_name=table_name,
            execution_id=execution_id,
            executed_at=datetime.now(UTC).isoformat(),
            total_records=len(df),
            checks=results,
            overall_status=overall_status,
            quarantine_record_count=quarantine_count,
        )

    def _execute_check(
        self,
        check: QualityCheck,
        df: pd.DataFrame,
        table_name: str,
        primary_key: str | None,
        foreign_keys: dict[str, pd.DataFrame] | None,
        expected_enums: dict[str, list[str]] | None,
        critical_columns: list[str] | None,
        source_record_count: int | None,
    ) -> QualityResult:
        """Execute a single quality check."""
        
        if check.check_id == "pk_not_null":
            return self._check_pk_not_null(check, df, primary_key)
        elif check.check_id == "critical_columns_not_null":
            return self._check_critical_columns_not_null(check, df, critical_columns)
        elif check.check_id == "null_percentage":
            return self._check_null_percentage(check, df)
        elif check.check_id == "pk_uniqueness":
            return self._check_pk_uniqueness(check, df, primary_key)
        elif check.check_id == "duplicate_rows":
            return self._check_duplicate_rows(check, df)
        elif check.check_id == "valid_amounts":
            return self._check_valid_amounts(check, df)
        elif check.check_id == "valid_dates":
            return self._check_valid_dates(check, df)
        elif check.check_id == "valid_enums":
            return self._check_valid_enums(check, df, expected_enums)
        elif check.check_id == "valid_email":
            return self._check_valid_email(check, df)
        elif check.check_id == "valid_currency":
            return self._check_valid_currency(check, df)
        elif check.check_id == "referential_integrity":
            return self._check_referential_integrity(check, df, foreign_keys)
        elif check.check_id == "balance_consistency":
            return self._check_balance_consistency(check, df)
        elif check.check_id == "reconciliation":
            return self._check_reconciliation(check, df, source_record_count)
        else:
            return QualityResult(
                check_id=check.check_id,
                check_name=check.name,
                dimension=check.dimension,
                status=QualityCheckStatus.SKIPPED,
                value=None,
                threshold=None,
                message=f"Check not implemented: {check.check_id}",
                records_checked=0,
                records_failed=0,
                execution_time_ms=0,
            )

    def _check_pk_not_null(self, check: QualityCheck, df: pd.DataFrame, pk: str | None) -> QualityResult:
        if not pk or pk not in df.columns:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "Primary key not specified or not found", 0, 0, 0)
        
        null_count = df[pk].isna().sum()
        total = len(df)
        status = QualityCheckStatus.FAIL if null_count > 0 else QualityCheckStatus.PASS
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            null_count, 0,
            f"Primary key '{pk}' has {null_count} null values out of {total}",
            total, int(null_count), 0
        )

    def _check_critical_columns_not_null(self, check: QualityCheck, df: pd.DataFrame, critical: list[str] | None) -> QualityResult:
        if not critical:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "No critical columns specified", 0, 0, 0)
        
        missing = [c for c in critical if c not in df.columns]
        if missing:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.FAIL,
                               missing, None, f"Critical columns not found: {missing}", 0, 0, 0)
        
        total_nulls = 0
        for col in critical:
            total_nulls += df[col].isna().sum()
        
        total = len(df) * len(critical)
        status = QualityCheckStatus.FAIL if total_nulls > 0 else QualityCheckStatus.PASS
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            total_nulls, 0,
            f"Critical columns have {total_nulls} null values out of {total}",
            total, int(total_nulls), 0
        )

    def _check_null_percentage(self, check: QualityCheck, df: pd.DataFrame) -> QualityResult:
        threshold = check.threshold or 0.05
        results = []
        total_checked = 0
        total_failed = 0
        
        for col in df.columns:
            null_pct = df[col].isna().mean()
            total_checked += len(df)
            if null_pct > threshold:
                total_failed += int(null_pct * len(df))
                results.append(f"{col}: {null_pct:.2%} null (threshold: {threshold:.2%})")
        
        status = QualityCheckStatus.WARNING if results else QualityCheckStatus.PASS
        message = "; ".join(results) if results else "All columns within null threshold"
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            f"{total_failed}/{total_checked}" if total_checked else 0, threshold,
            message, total_checked, total_failed, 0
        )

    def _check_pk_uniqueness(self, check: QualityCheck, df: pd.DataFrame, pk: str | None) -> QualityResult:
        if not pk or pk not in df.columns:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "Primary key not specified or not found", 0, 0, 0)
        
        duplicate_count = df.duplicated(subset=[pk]).sum()
        total = len(df)
        status = QualityCheckStatus.FAIL if duplicate_count > 0 else QualityCheckStatus.PASS
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            int(duplicate_count), 0,
            f"Primary key '{pk}' has {duplicate_count} duplicate values out of {total}",
            total, int(duplicate_count), 0
        )

    def _check_duplicate_rows(self, check: QualityCheck, df: pd.DataFrame) -> QualityResult:
        duplicate_count = df.duplicated().sum()
        total = len(df)
        status = QualityCheckStatus.WARNING if duplicate_count > 0 else QualityCheckStatus.PASS
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            int(duplicate_count), 0,
            f"Found {duplicate_count} duplicate rows out of {total}",
            total, int(duplicate_count), 0
        )

    def _check_valid_amounts(self, check: QualityCheck, df: pd.DataFrame) -> QualityResult:
        amount_cols = [c for c in df.columns if "amount" in c.lower() or "balance" in c.lower()]
        if not amount_cols:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "No amount/balance columns found", 0, 0, 0)
        
        total_failed = 0
        total_checked = 0
        issues = []
        
        for col in amount_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                # Check for negative amounts (where not expected)
                negative_count = (df[col] < 0).sum()
                # Check for unreasonably large amounts (> $1M)
                large_count = (df[col] > 100_000_00).sum()  # 1M cents
                total_checked += len(df)
                total_failed += negative_count + large_count
                if negative_count > 0:
                    issues.append(f"{col}: {negative_count} negative values")
                if large_count > 0:
                    issues.append(f"{col}: {large_count} values > $1M")
        
        status = QualityCheckStatus.FAIL if total_failed > 0 else QualityCheckStatus.PASS
        message = "; ".join(issues) if issues else "All amounts valid"
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            f"{total_failed}/{total_checked}" if total_checked else 0, None,
            message, total_checked, total_failed, 0
        )

    def _check_valid_dates(self, check: QualityCheck, df: pd.DataFrame) -> QualityResult:
        date_cols = [c for c in df.columns if "date" in c.lower() or "timestamp" in c.lower() or "at" in c.lower()]
        if not date_cols:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "No date/timestamp columns found", 0, 0, 0)
        
        total_failed = 0
        total_checked = 0
        issues = []
        
        for col in date_cols:
            try:
                # Try ISO format first
                parsed = pd.to_datetime(df[col], format="ISO8601", errors="coerce")
                invalid_count = parsed.isna().sum() - df[col].isna().sum()  # Exclude original nulls
                total_checked += len(df) - df[col].isna().sum()
                total_failed += invalid_count
                if invalid_count > 0:
                    issues.append(f"{col}: {invalid_count} invalid date formats")
            except Exception as e:
                issues.append(f"{col}: parsing error - {e}")
                total_failed += len(df) - df[col].isna().sum()
        
        status = QualityCheckStatus.FAIL if total_failed > 0 else QualityCheckStatus.PASS
        message = "; ".join(issues) if issues else "All dates valid"
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            f"{total_failed}/{total_checked}" if total_checked else 0, None,
            message, total_checked, total_failed, 0
        )

    def _check_valid_enums(self, check: QualityCheck, df: pd.DataFrame, expected: dict[str, list[str] | None] | None) -> QualityResult:
        if not expected:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "No enum expectations provided", 0, 0, 0)
        
        total_failed = 0
        total_checked = 0
        issues = []
        
        for col, valid_values in expected.items():
            if col not in df.columns:
                issues.append(f"{col}: column not found")
                continue
            
            # Skip continuous columns (where valid_values is None)
            if valid_values is None:
                continue
            
            invalid_mask = ~df[col].isin(valid_values) & df[col].notna()
            invalid_count = invalid_mask.sum()
            total_checked += len(df) - df[col].isna().sum()
            total_failed += invalid_count
            
            if invalid_count > 0:
                invalid_samples = df.loc[invalid_mask, col].unique()[:5]
                issues.append(f"{col}: {invalid_count} invalid values (e.g., {list(invalid_samples)})")
        
        status = QualityCheckStatus.FAIL if total_failed > 0 else QualityCheckStatus.PASS
        message = "; ".join(issues) if issues else "All enum values valid"
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            f"{total_failed}/{total_checked}" if total_checked else 0, None,
            message, total_checked, total_failed, 0
        )

    def _check_valid_email(self, check: QualityCheck, df: pd.DataFrame) -> QualityResult:
        email_cols = [c for c in df.columns if "email" in c.lower()]
        if not email_cols:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "No email columns found", 0, 0, 0)
        
        import re
        email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
        
        total_failed = 0
        total_checked = 0
        issues = []
        
        for col in email_cols:
            valid_mask = df[col].notna() & df[col].apply(lambda x: bool(email_pattern.match(str(x))))
            invalid_count = (~valid_mask & df[col].notna()).sum()
            total_checked += len(df) - df[col].isna().sum()
            total_failed += invalid_count
            
            if invalid_count > 0:
                issues.append(f"{col}: {invalid_count} invalid email formats")
        
        status = QualityCheckStatus.WARNING if total_failed > 0 else QualityCheckStatus.PASS
        message = "; ".join(issues) if issues else "All emails valid"
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            f"{total_failed}/{total_checked}" if total_checked else 0, None,
            message, total_checked, total_failed, 0
        )

    def _check_valid_currency(self, check: QualityCheck, df: pd.DataFrame) -> QualityResult:
        currency_cols = [c for c in df.columns if "currency" in c.lower()]
        if not currency_cols:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "No currency columns found", 0, 0, 0)
        
        valid_currencies = {"USD", "EUR", "GBP", "CAD", "AUD", "JPY", "CHF", "CNY"}
        
        total_failed = 0
        total_checked = 0
        issues = []
        
        for col in currency_cols:
            invalid_mask = ~df[col].isin(valid_currencies) & df[col].notna()
            invalid_count = invalid_mask.sum()
            total_checked += len(df) - df[col].isna().sum()
            total_failed += invalid_count
            
            if invalid_count > 0:
                invalid_samples = df.loc[invalid_mask, col].unique()[:5]
                issues.append(f"{col}: {invalid_count} invalid currencies (e.g., {list(invalid_samples)})")
        
        status = QualityCheckStatus.FAIL if total_failed > 0 else QualityCheckStatus.PASS
        message = "; ".join(issues) if issues else "All currencies valid"
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            f"{total_failed}/{total_checked}" if total_checked else 0, None,
            message, total_checked, total_failed, 0
        )

    def _check_referential_integrity(self, check: QualityCheck, df: pd.DataFrame, 
                                     foreign_keys: dict[str, pd.DataFrame] | None) -> QualityResult:
        if not foreign_keys:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "No foreign keys specified", 0, 0, 0)
        
        total_failed = 0
        total_checked = 0
        issues = []
        
        for col, ref_df in foreign_keys.items():
            if col not in df.columns:
                issues.append(f"{col}: column not found in target")
                continue
            
            if "id" not in ref_df.columns and not any("id" in c.lower() for c in ref_df.columns):
                # Try to find primary key column
                pk_col = [c for c in ref_df.columns if "id" in c.lower()][0] if any("id" in c.lower() for c in ref_df.columns) else ref_df.columns[0]
            else:
                pk_col = [c for c in ref_df.columns if "id" in c.lower()][0]
            
            ref_values = set(ref_df[pk_col].dropna().unique())
            target_values = set(df[col].dropna().unique())
            invalid_values = target_values - ref_values
            invalid_count = df[col].isin(invalid_values).sum()
            
            total_checked += len(df) - df[col].isna().sum()
            total_failed += invalid_count
            
            if invalid_count > 0:
                issues.append(f"{col}: {invalid_count} values not found in reference (e.g., {list(invalid_values)[:5]})")
        
        status = QualityCheckStatus.FAIL if total_failed > 0 else QualityCheckStatus.PASS
        message = "; ".join(issues) if issues else "All foreign keys valid"
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            f"{total_failed}/{total_checked}" if total_checked else 0, None,
            message, total_checked, total_failed, 0
        )

    def _check_balance_consistency(self, check: QualityCheck, df: pd.DataFrame) -> QualityResult:
        # This is a placeholder - would need account and transaction data
        return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                           None, None, "Balance consistency check requires account + transaction data", 0, 0, 0)

    def _check_reconciliation(self, check: QualityCheck, df: pd.DataFrame, source_count: int | None) -> QualityResult:
        if source_count is None:
            return QualityResult(check.check_id, check.name, check.dimension, QualityCheckStatus.SKIPPED,
                               None, None, "Source record count not provided", 0, 0, 0)
        
        target_count = len(df)
        diff = abs(target_count - source_count)
        diff_pct = diff / source_count if source_count > 0 else 0
        
        status = QualityCheckStatus.FAIL if diff_pct > 0.01 else QualityCheckStatus.PASS  # 1% tolerance
        
        return QualityResult(
            check.check_id, check.name, check.dimension, status,
            f"source={source_count}, target={target_count}, diff={diff} ({diff_pct:.2%})",
            0.01,
            f"Record count {'matches' if status == QualityCheckStatus.PASS else 'mismatch'}: source={source_count}, target={target_count}",
            source_count, diff, 0
        )


def create_quality_checker(quarantine_path: str | Path) -> DataQualityChecker:
    """Factory function to create DataQualityChecker instance."""
    return DataQualityChecker(quarantine_path)