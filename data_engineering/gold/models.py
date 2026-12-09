"""
Gold Layer Analytical Models

Creates analytical data models for:
- Customer transaction summaries
- Merchant performance
- Daily payment analytics
- Fraud investigation
- Customer support analytics
- Account-level risk indicators
"""

from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class GoldTable:
    """Represents a table in the gold layer."""
    table_name: str
    schema: pa.Schema
    partition_columns: list[str]
    location: str
    record_count: int
    last_updated: str
    description: str


class GoldModels:
    """
    Builds analytical gold layer models from silver data.
    """

    def __init__(self, silver_path: str | Path, gold_path: str | Path):
        self.silver_path = Path(silver_path)
        self.gold_path = Path(gold_path)
        self.gold_path.mkdir(parents=True, exist_ok=True)

    def _read_silver(self, table_name: str, filters: list | None = None) -> pd.DataFrame:
        """Read a silver table."""
        table_path = self.silver_path / table_name
        if not table_path.exists():
            raise FileNotFoundError(f"Silver table not found: {table_name}")
        
        dataset = pq.ParquetDataset(str(table_path), filters=filters)
        return dataset.read().to_pandas()
    
    def _empty_gold_table(self, table_name: str) -> GoldTable:
        """Create an empty gold table when dependencies are missing."""
        target_dir = self.gold_path / table_name
        target_dir.mkdir(parents=True, exist_ok=True)
        
        empty_df = pd.DataFrame()
        table = pa.Table.from_pandas(empty_df)
        output_file = target_dir / f"{table_name}_empty.parquet"
        pq.write_table(table, str(output_file))
        
        return GoldTable(
            table_name=table_name,
            schema=table.schema,
            partition_columns=[],
            location=str(target_dir),
            record_count=0,
            last_updated=datetime.now(UTC).isoformat(),
            description="Empty - dependencies not available",
        )

    def _convert_lists_to_strings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert list columns to comma-separated strings for Parquet compatibility."""
        df = df.copy()
        for col in df.columns:
            if df[col].dtype == "object":
                # Check if column contains lists
                sample = df[col].dropna()
                if len(sample) > 0 and isinstance(sample.iloc[0], list):
                    df[col] = df[col].apply(lambda x: ",".join(map(str, x)) if isinstance(x, list) else x)
        return df

    def _write_gold(self, df: pd.DataFrame, table_name: str, partition_columns: list[str] | None = None) -> GoldTable:
        """Write a DataFrame to gold layer."""
        # Convert list columns to strings for Parquet compatibility
        df = self._convert_lists_to_strings(df)
        
        target_dir = self.gold_path / table_name
        target_dir.mkdir(parents=True, exist_ok=True)
        
        table = pa.Table.from_pandas(df)
        
        if partition_columns:
            # Validate partition columns exist
            valid_partitions = [c for c in partition_columns if c in df.columns]
            if valid_partitions:
                pq.write_to_dataset(
                    table,
                    root_path=str(target_dir),
                    partition_cols=valid_partitions,
                    existing_data_behavior="overwrite_or_ignore",
                )
            else:
                output_file = target_dir / f"{table_name}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.parquet"
                pq.write_table(table, str(output_file))
        else:
            output_file = target_dir / f"{table_name}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.parquet"
            pq.write_table(table, str(output_file))
        
        return GoldTable(
            table_name=table_name,
            schema=table.schema,
            partition_columns=partition_columns or [],
            location=str(target_dir),
            record_count=len(df),
            last_updated=datetime.now(UTC).isoformat(),
            description="",
        )

    def build_customer_transaction_summary(self) -> GoldTable:
        """
        Build customer transaction summary model.
        
        Aggregates transaction data per customer with:
        - Total transaction count and volume
        - Average transaction amount
        - Transaction frequency
        - Merchant category breakdown
        - Fraud indicators
        """
        try:
            transactions = self._read_silver("transactions")
        except FileNotFoundError:
            return self._empty_gold_table("customer_transaction_summary")
        
        try:
            customers = self._read_silver("customers")
        except FileNotFoundError:
            # Create minimal customer info from transactions
            customers = pd.DataFrame({
                "customer_id": transactions["customer_id"].unique(),
                "name": "Unknown",
                "tier": "standard",
                "account_type": "checking",
                "balance_cents": 0,
                "currency": "USD",
                "risk_score": 0.0,
            })
        
        # Aggregate transactions per customer
        txn_agg = transactions.groupby("customer_id").agg(
            total_transactions=("transaction_id", "count"),
            total_amount_cents=("transaction_amount_cents", "sum"),
            avg_amount_cents=("transaction_amount_cents", "mean"),
            min_amount_cents=("transaction_amount_cents", "min"),
            max_amount_cents=("transaction_amount_cents", "max"),
            settled_count=("transaction_status", lambda x: (x == "settled").sum()),
            pending_count=("transaction_status", lambda x: (x == "pending").sum()),
            failed_count=("transaction_status", lambda x: (x == "failed").sum()),
            refunded_count=("transaction_status", lambda x: (x == "refunded").sum()),
            disputed_count=("transaction_status", lambda x: (x == "disputed").sum()),
            unique_merchants=("merchant_id", "nunique"),
            unique_categories=("merchant_category", "nunique"),
            fraud_transactions=("fraud_label", "sum"),
            max_fraud_score=("fraud_score", "max"),
            avg_fraud_score=("fraud_score", "mean"),
            first_transaction=("transaction_timestamp", "min"),
            last_transaction=("transaction_timestamp", "max"),
        ).reset_index()
        
        # Add merchant category breakdown
        category_pivot = transactions.pivot_table(
            index="customer_id",
            columns="merchant_category",
            values="transaction_amount_cents",
            aggfunc="sum",
            fill_value=0
        ).reset_index()
        category_pivot.columns = [f"category_{c}_cents" if c != "customer_id" else c for c in category_pivot.columns]
        
        # Merge with customer info
        customer_summary = customers[["customer_id", "name", "tier", "account_type", "balance_cents", "currency", "risk_score"]].copy()
        
        result = customer_summary.merge(txn_agg, on="customer_id", how="left")
        result = result.merge(category_pivot, on="customer_id", how="left")
        
        # Fill NaN for customers with no transactions
        numeric_cols = result.select_dtypes(include=["number"]).columns
        result[numeric_cols] = result[numeric_cols].fillna(0)
        
        # Calculate derived metrics
        result["transaction_frequency_per_month"] = (
            result["total_transactions"] / 
            ((pd.to_datetime(result["last_transaction"]) - pd.to_datetime(result["first_transaction"])).dt.days / 30).clip(lower=1)
        ).fillna(0)
        
        result["fraud_rate"] = (result["fraud_transactions"] / result["total_transactions"]).fillna(0)
        result["failed_rate"] = (result["failed_count"] / result["total_transactions"]).fillna(0)
        
        return self._write_gold(
            result,
            "customer_transaction_summary",
            partition_columns=["tier"],
        )

    def build_merchant_performance(self) -> GoldTable:
        """
        Build merchant performance model.
        
        Aggregates transaction data per merchant with:
        - Transaction volume and value
        - Customer reach
        - Fraud rates
        - Refund/dispute rates
        - Average ticket size
        """
        transactions = self._read_silver("transactions")
        merchants = self._read_silver("merchants")
        
        # Aggregate transactions per merchant
        merchant_agg = transactions.groupby("merchant_id").agg(
            total_transactions=("transaction_id", "count"),
            total_amount_cents=("transaction_amount_cents", "sum"),
            avg_amount_cents=("transaction_amount_cents", "mean"),
            median_amount_cents=("transaction_amount_cents", "median"),
            unique_customers=("customer_id", "nunique"),
            settled_count=("transaction_status", lambda x: (x == "settled").sum()),
            failed_count=("transaction_status", lambda x: (x == "failed").sum()),
            refunded_count=("transaction_status", lambda x: (x == "refunded").sum()),
            disputed_count=("transaction_status", lambda x: (x == "disputed").sum()),
            fraud_transactions=("fraud_label", "sum"),
            max_fraud_score=("fraud_score", "max"),
            avg_fraud_score=("fraud_score", "mean"),
            payment_methods=("payment_method", lambda x: ",".join(x.unique())),
            first_transaction=("transaction_timestamp", "min"),
            last_transaction=("transaction_timestamp", "max"),
        ).reset_index()
        
        # Merge with merchant info
        merchant_info = merchants[["merchant_id", "name", "category", "subcategory", "city", "state", "mcc_code", "risk_level"]].copy()
        
        result = merchant_info.merge(merchant_agg, on="merchant_id", how="left")
        
        # Fill NaN for merchants with no transactions
        numeric_cols = result.select_dtypes(include=["number"]).columns
        result[numeric_cols] = result[numeric_cols].fillna(0)
        
        # Calculate derived metrics
        result["fraud_rate"] = (result["fraud_transactions"] / result["total_transactions"]).fillna(0)
        result["failed_rate"] = (result["failed_count"] / result["total_transactions"]).fillna(0)
        result["refund_rate"] = (result["refunded_count"] / result["total_transactions"]).fillna(0)
        result["dispute_rate"] = (result["disputed_count"] / result["total_transactions"]).fillna(0)
        result["avg_ticket_size_cents"] = result["avg_amount_cents"]
        
        return self._write_gold(
            result,
            "merchant_performance",
            partition_columns=["category", "risk_level"],
        )

    def build_daily_payment_analytics(self) -> GoldTable:
        """
        Build daily payment analytics model.
        
        Daily aggregates with:
        - Transaction volume and value
        - Success/failure rates
        - Fraud trends
        - Payment method breakdown
        - Category trends
        """
        transactions = self._read_silver("transactions")
        
        # Ensure timestamp is datetime
        transactions["transaction_date"] = pd.to_datetime(transactions["transaction_timestamp"]).dt.date
        
        # Daily aggregates
        daily = transactions.groupby("transaction_date").agg(
            total_transactions=("transaction_id", "count"),
            total_amount_cents=("transaction_amount_cents", "sum"),
            avg_amount_cents=("transaction_amount_cents", "mean"),
            unique_customers=("customer_id", "nunique"),
            unique_merchants=("merchant_id", "nunique"),
            settled_count=("transaction_status", lambda x: (x == "settled").sum()),
            pending_count=("transaction_status", lambda x: (x == "pending").sum()),
            failed_count=("transaction_status", lambda x: (x == "failed").sum()),
            refunded_count=("transaction_status", lambda x: (x == "refunded").sum()),
            disputed_count=("transaction_status", lambda x: (x == "disputed").sum()),
            fraud_transactions=("fraud_label", "sum"),
            total_fraud_score=("fraud_score", "sum"),
        ).reset_index()
        
        # Payment method breakdown
        method_pivot = transactions.pivot_table(
            index="transaction_date",
            columns="payment_method",
            values="transaction_id",
            aggfunc="count",
            fill_value=0
        ).reset_index()
        method_pivot.columns = [f"method_{c}" if c != "transaction_date" else c for c in method_pivot.columns]
        
        # Category breakdown
        category_pivot = transactions.pivot_table(
            index="transaction_date",
            columns="merchant_category",
            values="transaction_amount_cents",
            aggfunc="sum",
            fill_value=0
        ).reset_index()
        category_pivot.columns = [f"cat_{c}_cents" if c != "transaction_date" else c for c in category_pivot.columns]
        
        # Merge
        result = daily.merge(method_pivot, on="transaction_date", how="left")
        result = result.merge(category_pivot, on="transaction_date", how="left")
        
        # Calculate rates
        daily["success_rate"] = daily["settled_count"] / daily["total_transactions"]
        daily["failure_rate"] = daily["failed_count"] / daily["total_transactions"]
        daily["fraud_rate"] = daily["fraud_transactions"] / daily["total_transactions"]
        daily["avg_fraud_score"] = daily["total_fraud_score"] / daily["total_transactions"]
        
        # Convert date to string for partitioning
        daily["transaction_date"] = daily["transaction_date"].astype(str)
        
        return self._write_gold(
            daily,
            "daily_payment_analytics",
            partition_columns=["transaction_date"],
        )

    def build_fraud_investigation(self) -> GoldTable:
        """
        Build fraud investigation model.
        
        Detailed fraud signals for investigation:
        - High-risk transactions
        - Customer risk profiles
        - Merchant risk profiles
        - Velocity checks
        - Geographic anomalies
        """
        try:
            transactions = self._read_silver("transactions")
        except FileNotFoundError:
            return self._empty_gold_table("fraud_investigation")
        
        try:
            customers = self._read_silver("customers")
        except FileNotFoundError:
            customers = pd.DataFrame({
                "customer_id": transactions["customer_id"].unique(),
                "tier": "standard",
                "risk_score": 0.0,
            })
        
        try:
            merchants = self._read_silver("merchants")
        except FileNotFoundError:
            merchants = pd.DataFrame({
                "merchant_id": transactions["merchant_id"].unique(),
                "category": "unknown",
                "risk_level": "low",
            })
        
        # Focus on suspicious transactions
        suspicious = transactions[
            (transactions["fraud_label"] == 1) | 
            (transactions["fraud_score"] > 0.7) |
            (transactions["transaction_status"] == "disputed")
        ].copy()
        
        if suspicious.empty:
            # Create empty result with schema
            result = pd.DataFrame(columns=[
                "transaction_id", "customer_id", "merchant_id", "transaction_timestamp",
                "transaction_amount_cents", "currency", "merchant_category", "payment_method",
                "transaction_status", "fraud_label", "fraud_score", "customer_tier",
                "customer_risk_score", "merchant_category", "merchant_risk_level",
                "velocity_1h", "velocity_24h", "amount_zscore"
            ])
        else:
            # Enrich with customer and merchant info
            customer_info = customers[["customer_id", "tier", "risk_score"]].rename(
                columns={"tier": "customer_tier", "risk_score": "customer_risk_score"}
            )
            merchant_info = merchants[["merchant_id", "category", "risk_level"]].rename(
                columns={"category": "merchant_category", "risk_level": "merchant_risk_level"}
            )
            
            suspicious = suspicious.merge(customer_info, on="customer_id", how="left")
            suspicious = suspicious.merge(merchant_info, on="merchant_id", how="left")
            
            # Calculate velocity features
            suspicious["transaction_timestamp"] = pd.to_datetime(suspicious["transaction_timestamp"])
            suspicious = suspicious.sort_values(["customer_id", "transaction_timestamp"])
            
            # 1-hour velocity
            suspicious["velocity_1h"] = suspicious.groupby("customer_id")["transaction_timestamp"].transform(
                lambda x: x.diff().dt.total_seconds().le(3600).cumsum()
            )
            
            # 24-hour velocity
            suspicious["velocity_24h"] = suspicious.groupby("customer_id")["transaction_timestamp"].transform(
                lambda x: x.diff().dt.total_seconds().le(86400).cumsum()
            )
            
            # Amount z-score per customer
            customer_stats = transactions.groupby("customer_id")["transaction_amount_cents"].agg(["mean", "std"]).reset_index()
            customer_stats.columns = ["customer_id", "cust_avg_amount", "cust_std_amount"]
            suspicious = suspicious.merge(customer_stats, on="customer_id", how="left")
            suspicious["amount_zscore"] = (
                (suspicious["transaction_amount_cents"] - suspicious["cust_avg_amount"]) / 
                suspicious["cust_std_amount"].replace(0, 1)
            ).fillna(0)
            
            result = suspicious
        
        return self._write_gold(
            result,
            "fraud_investigation",
            partition_columns=["fraud_label", "transaction_status"],
        )

    def build_customer_support_analytics(self) -> GoldTable:
        """
        Build customer support analytics model.
        
        Support ticket analytics:
        - Ticket volume by category/priority
        - Resolution times
        - Agent performance
        - Customer satisfaction
        - Escalation rates
        """
        try:
            tickets = self._read_silver("support_tickets")
        except FileNotFoundError:
            return self._empty_gold_table("customer_support_analytics")
        
        try:
            customers = self._read_silver("customers")
        except FileNotFoundError:
            customers = pd.DataFrame({
                "customer_id": tickets["customer_id"].unique(),
                "name": "Unknown",
                "tier": "standard",
                "account_type": "checking",
            })
        
        # Ensure datetime
        for col in ["created_at", "updated_at", "resolved_at"]:
            if col in tickets.columns:
                tickets[col] = pd.to_datetime(tickets[col], errors="coerce", utc=True)
        
        # Ticket aggregates
        ticket_agg = tickets.groupby("customer_id").agg(
            total_tickets=("ticket_id", "count"),
            open_tickets=("status", lambda x: (x == "open").sum()),
            resolved_tickets=("status", lambda x: (x == "resolved").sum()),
            escalated_tickets=("status", lambda x: (x == "escalated").sum()),
            avg_resolution_hours=("resolved_at", lambda x: 
                (x - tickets.loc[x.index, "created_at"]).dt.total_seconds().mean() / 3600 
                if len(x) > 0 else None),
            avg_satisfaction=("satisfaction_score", "mean"),
            categories=("category", lambda x: ",".join(x.unique())),
            priorities=("priority", lambda x: ",".join(x.unique())),
        ).reset_index()
        
        # Merge with customer info
        customer_info = customers[["customer_id", "name", "tier", "account_type"]].copy()
        result = customer_info.merge(ticket_agg, on="customer_id", how="left")
        
        # Fill NaN
        numeric_cols = result.select_dtypes(include=["number"]).columns
        result[numeric_cols] = result[numeric_cols].fillna(0)
        
        # Calculate rates
        result["resolution_rate"] = (result["resolved_tickets"] / result["total_tickets"]).fillna(0)
        result["escalation_rate"] = (result["escalated_tickets"] / result["total_tickets"]).fillna(0)
        
        return self._write_gold(
            result,
            "customer_support_analytics",
            partition_columns=["tier"],
        )

    def build_account_risk_indicators(self) -> GoldTable:
        """
        Build account-level risk indicators model.
        
        Risk signals per account:
        - Transaction velocity
        - Failed transaction rate
        - Fraud exposure
        - Balance volatility
        - Geographic diversity
        """
        try:
            transactions = self._read_silver("transactions")
        except FileNotFoundError:
            return self._empty_gold_table("account_risk_indicators")
        
        try:
            accounts = self._read_silver("accounts")
        except FileNotFoundError:
            accounts = pd.DataFrame({
                "account_id": transactions["account_id"].unique(),
                "customer_id": transactions["customer_id"].unique(),
                "account_type": "checking",
                "balance_cents": 0,
                "status": "active",
            })
        
        try:
            customers = self._read_silver("customers")
        except FileNotFoundError:
            customers = pd.DataFrame({
                "customer_id": transactions["customer_id"].unique(),
                "tier": "standard",
                "risk_score": 0.0,
            })
        
        # Aggregate per account
        account_agg = transactions.groupby("account_id").agg(
            total_transactions=("transaction_id", "count"),
            total_amount_cents=("transaction_amount_cents", "sum"),
            avg_amount_cents=("transaction_amount_cents", "mean"),
            std_amount_cents=("transaction_amount_cents", "std"),
            failed_count=("transaction_status", lambda x: (x == "failed").sum()),
            fraud_transactions=("fraud_label", "sum"),
            max_fraud_score=("fraud_score", "max"),
            avg_fraud_score=("fraud_score", "mean"),
            unique_merchants=("merchant_id", "nunique"),
            unique_categories=("merchant_category", "nunique"),
            unique_locations=("transaction_location", "nunique"),
            payment_methods=("payment_method", lambda x: ",".join(x.unique())),
            first_transaction=("transaction_timestamp", "min"),
            last_transaction=("transaction_timestamp", "max"),
        ).reset_index()
        
        # Merge with account and customer info
        account_info = accounts[["account_id", "customer_id", "account_type", "balance_cents", "status"]].copy()
        customer_info = customers[["customer_id", "tier", "risk_score"]].rename(
            columns={"risk_score": "customer_risk_score"}
        ).copy()
        
        result = account_info.merge(account_agg, on="account_id", how="left")
        result = result.merge(customer_info, on="customer_id", how="left")
        
        # Fill NaN
        numeric_cols = result.select_dtypes(include=["number"]).columns
        result[numeric_cols] = result[numeric_cols].fillna(0)
        
        # Calculate risk indicators
        result["failed_rate"] = (result["failed_count"] / result["total_transactions"]).fillna(0)
        result["fraud_rate"] = (result["fraud_transactions"] / result["total_transactions"]).fillna(0)
        result["amount_volatility"] = (result["std_amount_cents"] / result["avg_amount_cents"]).fillna(0)
        
        # Velocity (transactions per day)
        result["first_transaction"] = pd.to_datetime(result["first_transaction"], errors="coerce")
        result["last_transaction"] = pd.to_datetime(result["last_transaction"], errors="coerce")
        result["active_days"] = (result["last_transaction"] - result["first_transaction"]).dt.days.clip(lower=1)
        result["daily_velocity"] = (result["total_transactions"] / result["active_days"]).fillna(0)
        
        # Risk score composite
        result["composite_risk_score"] = (
            result["failed_rate"] * 0.2 +
            result["fraud_rate"] * 0.3 +
            result["amount_volatility"] * 0.1 +
            (result["daily_velocity"] / 100).clip(upper=1) * 0.2 +
            result["customer_risk_score"] * 0.2
        ).clip(0, 1)
        
        return self._write_gold(
            result,
            "account_risk_indicators",
            partition_columns=["account_type", "status"],
        )

    def build_all(self) -> dict[str, GoldTable]:
        """Build all gold layer models."""
        results = {}
        
        models = [
            ("customer_transaction_summary", self.build_customer_transaction_summary),
            ("merchant_performance", self.build_merchant_performance),
            ("daily_payment_analytics", self.build_daily_payment_analytics),
            ("fraud_investigation", self.build_fraud_investigation),
            ("customer_support_analytics", self.build_customer_support_analytics),
            ("account_risk_indicators", self.build_account_risk_indicators),
        ]
        
        for name, builder in models:
            print(f"Building {name}...")
            try:
                gold_table = builder()
                gold_table.description = self._get_model_description(name)
                results[name] = gold_table
                print(f"  ✓ {name}: {gold_table.record_count} records")
            except Exception as e:
                print(f"  ✗ {name}: Failed - {e}")
                results[name] = GoldTable(
                    table_name=name,
                    schema=pa.schema([]),
                    partition_columns=[],
                    location="",
                    record_count=0,
                    last_updated=datetime.now(UTC).isoformat(),
                    description="",
                )
        
        return results

    def _get_model_description(self, model_name: str) -> str:
        """Get description for a gold model."""
        descriptions = {
            "customer_transaction_summary": "Aggregated transaction metrics per customer including volume, value, frequency, and fraud indicators",
            "merchant_performance": "Merchant-level performance metrics including transaction volume, customer reach, fraud rates, and refund/dispute rates",
            "daily_payment_analytics": "Daily payment analytics with transaction volume, success/failure rates, fraud trends, and payment method breakdown",
            "fraud_investigation": "Detailed fraud signals for investigation including high-risk transactions, velocity checks, and anomaly scores",
            "customer_support_analytics": "Support ticket analytics including volume, resolution times, satisfaction scores, and escalation rates",
            "account_risk_indicators": "Account-level risk indicators including velocity, failed rates, fraud exposure, and composite risk scores",
        }
        return descriptions.get(model_name, "")

    def read_gold_table(self, table_name: str, filters: list | None = None) -> pd.DataFrame:
        """Read a gold table as DataFrame."""
        table_path = self.gold_path / table_name
        if not table_path.exists():
            raise FileNotFoundError(f"Gold table not found: {table_name}")
        
        dataset = pq.ParquetDataset(str(table_path), filters=filters)
        return dataset.read().to_pandas()


def create_gold_models(silver_path: str | Path, gold_path: str | Path) -> GoldModels:
    """Factory function to create GoldModels instance."""
    return GoldModels(silver_path, gold_path)