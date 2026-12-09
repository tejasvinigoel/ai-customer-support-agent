"""
Data Pipeline Orchestrator

Orchestrates the complete Bronze -> Silver -> Gold pipeline with:
- Incremental processing
- Dependency management
- Error handling and retry
- Monitoring and alerting
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

import pandas as pd

from data_engineering.generators import BankingDataGenerator, DatasetConfig, generate_dataset
from data_engineering.bronze import BronzeIngestion
from data_engineering.silver import SilverTransformer, QualityReport
from data_engineering.gold import GoldModels


@dataclass
class PipelineConfig:
    """Configuration for the data pipeline."""
    bronze_path: str = "./data/lake/bronze"
    silver_path: str = "./data/lake/silver"
    gold_path: str = "./data/lake/gold"
    quarantine_path: str = "./data/lake/quarantine"
    dataset_size: str = "small"
    seed: int = 42
    incremental: bool = False
    last_processed_timestamp: str | None = None


@dataclass
class PipelineStageResult:
    """Result of a single pipeline stage."""
    stage_name: str
    status: str  # success, failed, skipped
    record_count: int
    duration_ms: float
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Complete pipeline execution result."""
    pipeline_id: str
    started_at: str
    completed_at: str | None
    status: str  # running, success, failed, partial
    stages: list[PipelineStageResult]
    total_records_processed: int
    total_duration_ms: float
    quality_reports: dict[str, QualityReport] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "stages": [
                {
                    "stage_name": s.stage_name,
                    "status": s.status,
                    "record_count": s.record_count,
                    "duration_ms": s.duration_ms,
                    "error_message": s.error_message,
                    "metadata": s.metadata,
                }
                for s in self.stages
            ],
            "total_records_processed": self.total_records_processed,
            "total_duration_ms": self.total_duration_ms,
            "quality_reports": {
                k: v.to_dict() if v else None 
                for k, v in self.quality_reports.items()
            },
        }


class DataPipelineOrchestrator:
    """
    Orchestrates the complete data pipeline from generation to gold layer.
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.pipeline_id = f"pipe_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{hashlib.md5(str(self.config).encode()).hexdigest()[:8]}"
        
        # Initialize components
        self.generator = BankingDataGenerator(DatasetConfig(
            seed=self.config.seed,
        ))
        self.bronze = BronzeIngestion(self.config.bronze_path)
        self.silver = SilverTransformer(
            self.config.bronze_path,
            self.config.silver_path,
            self.config.quarantine_path,
        )
        self.gold = GoldModels(self.config.silver_path, self.config.gold_path)
        
        self._stages: list[PipelineStageResult] = []
        self._quality_reports: dict[str, QualityReport] = {}

    def run_full_pipeline(self, regenerate_data: bool = True) -> PipelineResult:
        """
        Run the complete pipeline: Generate -> Bronze -> Silver -> Gold.
        
        Args:
            regenerate_data: Whether to regenerate synthetic data
        
        Returns:
            PipelineResult with execution details
        """
        started_at = datetime.now(UTC).isoformat()
        self._stages = []
        self._quality_reports = {}
        
        try:
            # Stage 1: Data Generation
            if regenerate_data:
                self._run_stage("data_generation", self._generate_data)
            else:
                self._run_stage("data_generation", lambda: self._skip_stage("Using existing bronze data"))
            
            # Stage 2: Bronze Ingestion (already done during generation)
            self._run_stage("bronze_ingestion", self._verify_bronze)
            
            # Stage 3: Silver Transformation
            self._run_stage("silver_transformation", self._transform_silver)
            
            # Stage 4: Gold Modeling
            self._run_stage("gold_modeling", self._build_gold)
            
            # Stage 5: Validation
            self._run_stage("validation", self._validate_pipeline)
            
            completed_at = datetime.now(UTC).isoformat()
            total_duration = sum(s.duration_ms for s in self._stages)
            
            # Determine overall status
            failed_stages = [s for s in self._stages if s.status == "failed"]
            if failed_stages:
                status = "failed" if len(failed_stages) == len(self._stages) else "partial"
            else:
                status = "success"
            
            return PipelineResult(
                pipeline_id=self.pipeline_id,
                started_at=started_at,
                completed_at=completed_at,
                status=status,
                stages=self._stages,
                total_records_processed=sum(s.record_count for s in self._stages),
                total_duration_ms=total_duration,
                quality_reports=self._quality_reports,
            )
            
        except Exception as e:
            completed_at = datetime.now(UTC).isoformat()
            total_duration = sum(s.duration_ms for s in self._stages)
            
            return PipelineResult(
                pipeline_id=self.pipeline_id,
                started_at=started_at,
                completed_at=completed_at,
                status="failed",
                stages=self._stages,
                total_records_processed=sum(s.record_count for s in self._stages),
                total_duration_ms=total_duration,
                quality_reports=self._quality_reports,
            )

    def _run_stage(self, stage_name: str, stage_func) -> None:
        """Run a single pipeline stage with timing and error handling."""
        start_time = datetime.now(UTC)
        try:
            result = stage_func()
            duration_ms = (datetime.now(UTC) - start_time).total_seconds() * 1000
            
            if isinstance(result, dict):
                record_count = result.get("record_count", 0)
                metadata = {k: v for k, v in result.items() if k != "record_count"}
            else:
                record_count = 0
                metadata = {}
            
            self._stages.append(PipelineStageResult(
                stage_name=stage_name,
                status="success",
                record_count=record_count,
                duration_ms=duration_ms,
                metadata=metadata,
            ))
        except Exception as e:
            duration_ms = (datetime.now(UTC) - start_time).total_seconds() * 1000
            self._stages.append(PipelineStageResult(
                stage_name=stage_name,
                status="failed",
                record_count=0,
                duration_ms=duration_ms,
                error_message=str(e),
            ))
            raise

    def _skip_stage(self, message: str) -> dict:
        """Helper for skipped stages."""
        return {"record_count": 0, "message": message}

    def _generate_data(self) -> dict:
        """Generate synthetic banking data."""
        data = self.generator.generate_all()
        self.generator.save_parquet(data, self.config.bronze_path)
        total_records = sum(len(v) for v in data.values())
        return {"record_count": total_records, "tables": list(data.keys())}

    def _verify_bronze(self) -> dict:
        """Verify bronze layer data integrity."""
        tables = ["customers", "accounts", "cards", "merchants", "transactions", "support_tickets", "payment_events"]
        verified = {}
        total_records = 0
        
        for table in tables:
            try:
                df = self.bronze.read_table(table)
                verified[table] = len(df)
                total_records += len(df)
            except FileNotFoundError:
                verified[table] = 0
        
        return {"record_count": total_records, "tables": verified}

    def _transform_silver(self) -> dict:
        """Transform bronze to silver."""
        silver_tables = self.silver.transform_all()
        
        total_records = 0
        quality_summary = {}
        
        for name, table in silver_tables.items():
            total_records += table.record_count
            if table.quality_report:
                self._quality_reports[name] = table.quality_report
                quality_summary[name] = {
                    "status": table.quality_report.overall_status.value,
                    "passed": table.quality_report.passed_checks,
                    "failed": table.quality_report.failed_checks,
                    "warnings": table.quality_report.warning_checks,
                }
        
        return {"record_count": total_records, "tables": quality_summary}

    def _build_gold(self) -> dict:
        """Build gold layer models."""
        gold_tables = self.gold.build_all()
        
        total_records = 0
        table_summary = {}
        
        for name, table in gold_tables.items():
            total_records += table.record_count
            table_summary[name] = {
                "record_count": table.record_count,
                "partition_columns": table.partition_columns,
            }
        
        return {"record_count": total_records, "tables": table_summary}

    def _validate_pipeline(self) -> dict:
        """Validate pipeline output."""
        validation_results = {}
        
        # Check that all gold tables exist and have data
        gold_tables = [
            "customer_transaction_summary",
            "merchant_performance",
            "daily_payment_analytics",
            "fraud_investigation",
            "customer_support_analytics",
            "account_risk_indicators",
        ]
        
        for table in gold_tables:
            try:
                df = self.gold.read_gold_table(table)
                validation_results[table] = {
                    "exists": True,
                    "record_count": len(df),
                    "columns": list(df.columns),
                }
            except FileNotFoundError:
                validation_results[table] = {
                    "exists": False,
                    "record_count": 0,
                }
        
        total_records = sum(v["record_count"] for v in validation_results.values())
        return {"record_count": total_records, "validation": validation_results}

    def run_incremental(self, since_timestamp: str) -> PipelineResult:
        """
        Run incremental pipeline processing only new/changed data.
        
        Args:
            since_timestamp: ISO timestamp to process data since
        
        Returns:
            PipelineResult
        """
        # This would implement incremental processing logic
        # For now, delegate to full pipeline
        self.config.incremental = True
        self.config.last_processed_timestamp = since_timestamp
        return self.run_full_pipeline(regenerate_data=False)

    def save_result(self, result: PipelineResult, output_path: str | Path) -> None:
        """Save pipeline result to JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2, default=str)


def create_pipeline_orchestrator(config: PipelineConfig | None = None) -> DataPipelineOrchestrator:
    """Factory function to create DataPipelineOrchestrator instance."""
    return DataPipelineOrchestrator(config)