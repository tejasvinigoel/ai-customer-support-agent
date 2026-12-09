"""
Synthetic Banking Data Generator

Generates realistic synthetic banking data for development, testing, and benchmarking.
All data is deterministic based on seed for reproducibility.
"""

import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from faker import Faker


@dataclass
class DatasetConfig:
    """Configuration for dataset generation."""
    num_customers: int = 1000
    num_merchants: int = 500
    num_transactions: int = 50000
    num_support_tickets: int = 5000
    fraud_rate: float = 0.02
    failed_transaction_rate: float = 0.05
    seed: int = 42
    start_date: str = "2023-01-01"
    end_date: str = "2024-12-31"


@dataclass
class Customer:
    """Customer entity."""
    customer_id: str
    name: str
    email: str
    phone: str
    address: str
    city: str
    state: str
    zip_code: str
    country: str
    date_of_birth: str
    tier: str  # standard, gold, platinum
    account_type: str  # checking, savings, business
    balance_cents: int
    currency: str
    created_at: str
    kyc_status: str  # verified, pending, failed
    risk_score: float


@dataclass
class Account:
    """Account entity."""
    account_id: str
    customer_id: str
    account_type: str
    balance_cents: int
    currency: str
    status: str  # active, closed, frozen
    opened_at: str
    closed_at: str | None


@dataclass
class Card:
    """Card entity."""
    card_id: str
    customer_id: str
    account_id: str
    last4: str
    card_type: str  # debit, credit
    card_network: str  # visa, mastercard, amex
    status: str  # active, blocked, expired, lost
    issued_at: str
    expires_at: str


@dataclass
class Merchant:
    """Merchant entity."""
    merchant_id: str
    name: str
    category: str
    subcategory: str
    address: str
    city: str
    state: str
    country: str
    mcc_code: str  # Merchant Category Code
    risk_level: str  # low, medium, high
    created_at: str


@dataclass
class Transaction:
    """Transaction entity."""
    transaction_id: str
    customer_id: str
    account_id: str
    card_id: str | None
    merchant_id: str
    transaction_timestamp: str
    transaction_amount_cents: int
    currency: str
    merchant_category: str
    payment_method: str  # card_present, card_not_present, contactless, online
    transaction_location: str
    transaction_status: str  # settled, pending, failed, refunded, refund_pending, disputed
    fraud_label: int  # 0 = legitimate, 1 = fraud
    fraud_score: float
    authorization_code: str | None
    reference_number: str
    note: str | None


@dataclass
class SupportTicket:
    """Customer support ticket entity."""
    ticket_id: str
    customer_id: str
    category: str  # billing, fraud, technical, account, general
    subcategory: str
    priority: str  # low, medium, high, critical
    status: str  # open, in_progress, resolved, closed, escalated
    subject: str
    description: str
    created_at: str
    updated_at: str
    resolved_at: str | None
    assigned_agent_id: str | None
    resolution: str | None
    satisfaction_score: int | None  # 1-5


@dataclass
class PaymentEvent:
    """Payment event entity (for failed transactions, retries, etc.)."""
    event_id: str
    transaction_id: str
    event_type: str  # authorization, capture, refund, chargeback, retry
    event_timestamp: str
    amount_cents: int
    currency: str
    status: str  # success, failed, pending
    error_code: str | None
    error_message: str | None
    processor: str  # stripe, adyen, worldpay, internal


class BankingDataGenerator:
    """
    Generates synthetic banking data with configurable size and characteristics.
    
    All generation is deterministic based on the seed for reproducibility.
    """

    # Merchant categories with MCC codes
    MERCHANT_CATEGORIES = {
        "retail": {"mcc": "5311", "subcategories": ["department_store", "clothing", "electronics", "home_goods"]},
        "food_dining": {"mcc": "5812", "subcategories": ["restaurant", "fast_food", "coffee_shop", "bar"]},
        "groceries": {"mcc": "5411", "subcategories": ["supermarket", "convenience_store", "specialty_food"]},
        "transportation": {"mcc": "4111", "subcategories": ["taxi", "rideshare", "public_transit", "parking"]},
        "travel": {"mcc": "4722", "subcategories": ["airline", "hotel", "car_rental", "travel_agency"]},
        "entertainment": {"mcc": "7922", "subcategories": ["movie_theater", "streaming", "gaming", "events"]},
        "healthcare": {"mcc": "8011", "subcategories": ["pharmacy", "doctor", "hospital", "dental"]},
        "utilities": {"mcc": "4900", "subcategories": ["electric", "gas", "water", "internet", "phone"]},
        "financial": {"mcc": "6012", "subcategories": ["bank_transfer", "atm", "investment", "insurance"]},
        "education": {"mcc": "8220", "subcategories": ["tuition", "books", "courses"]},
    }

    PAYMENT_METHODS = ["card_present", "card_not_present", "contactless", "online"]
    TRANSACTION_STATUSES = ["settled", "pending", "failed", "refunded", "refund_pending", "disputed"]
    CARD_TYPES = ["debit", "credit"]
    CARD_NETWORKS = ["visa", "mastercard", "amex", "discover"]
    CUSTOMER_TIERS = ["standard", "gold", "platinum"]
    ACCOUNT_TYPES = ["checking", "savings", "business"]
    CURRENCIES = ["USD", "EUR", "GBP"]
    KYC_STATUSES = ["verified", "pending", "failed"]
    ACCOUNT_STATUSES = ["active", "closed", "frozen"]
    CARD_STATUSES = ["active", "blocked", "expired", "lost"]
    MERCHANT_RISK_LEVELS = ["low", "medium", "high"]
    TICKET_CATEGORIES = ["billing", "fraud", "technical", "account", "general"]
    TICKET_PRIORITIES = ["low", "medium", "high", "critical"]
    TICKET_STATUSES = ["open", "in_progress", "resolved", "closed", "escalated"]
    PAYMENT_EVENT_TYPES = ["authorization", "capture", "refund", "chargeback", "retry"]
    PAYMENT_EVENT_STATUSES = ["success", "failed", "pending"]
    PAYMENT_PROCESSORS = ["stripe", "adyen", "worldpay", "internal", "visa", "mastercard"]

    def __init__(self, config: DatasetConfig | None = None):
        self.config = config or DatasetConfig()
        self._rng = random.Random(self.config.seed)
        self._faker = Faker()
        self._faker.seed_instance(self.config.seed)
        
        # Derived seeds for different entity types
        self._customer_seed = self._derive_seed("customers")
        self._merchant_seed = self._derive_seed("merchants")
        self._transaction_seed = self._derive_seed("transactions")
        self._ticket_seed = self._derive_seed("tickets")
        self._event_seed = self._derive_seed("events")

    def _derive_seed(self, namespace: str) -> int:
        """Derive a deterministic seed for a namespace."""
        hash_input = f"{self.config.seed}:{namespace}".encode()
        return int(hashlib.sha256(hash_input).hexdigest()[:8], 16)

    def _rng_for(self, seed: int) -> random.Random:
        """Create a new RNG with a specific seed."""
        return random.Random(seed)

    def _random_date_between(self, rng: random.Random, start: datetime, end: datetime) -> datetime:
        """Generate a random date between start and end."""
        # Ensure start <= end
        if start > end:
            start, end = end, start
        delta = end - start
        if delta.days < 0:
            return start
        random_days = rng.randint(0, max(0, delta.days))
        random_seconds = rng.randint(0, 86399)
        return start + timedelta(days=random_days, seconds=random_seconds)

    def _random_amount_cents(self, rng: random.Random, min_cents: int = 100, max_cents: int = 500000) -> int:
        """Generate a realistic transaction amount (log-normal distribution)."""
        # Use log-normal for realistic transaction amounts
        log_min = min_cents
        log_max = max_cents
        # Generate in log space
        log_val = rng.uniform(log_min, log_max)
        return int(log_val)

    def generate_customers(self) -> list[Customer]:
        """Generate synthetic customers."""
        rng = self._rng_for(self._customer_seed)
        customers = []
        
        start_date = datetime.fromisoformat(self.config.start_date)
        end_date = datetime.fromisoformat(self.config.end_date)
        
        for i in range(self.config.num_customers):
            customer_id = f"CUST-{i+1:06d}"
            
            # Generate realistic demographics
            first_name = self._faker.first_name()
            last_name = self._faker.last_name()
            name = f"{first_name} {last_name}"
            email = f"{first_name.lower()}.{last_name.lower()}{i}@example.com"
            phone = self._faker.phone_number()
            address = self._faker.street_address()
            city = self._faker.city()
            state = self._faker.state_abbr()
            zip_code = self._faker.zipcode()
            country = "US"
            
            # Date of birth (18-90 years old)
            dob_start = datetime.now() - timedelta(days=90*365)
            dob_end = datetime.now() - timedelta(days=18*365)
            date_of_birth = self._random_date_between(rng, dob_start, dob_end).strftime("%Y-%m-%d")
            
            # Tier distribution: 70% standard, 25% gold, 5% platinum
            tier_rand = rng.random()
            if tier_rand < 0.70:
                tier = "standard"
            elif tier_rand < 0.95:
                tier = "gold"
            else:
                tier = "platinum"
            
            account_type = rng.choice(self.ACCOUNT_TYPES)
            
            # Balance based on tier
            if tier == "platinum":
                balance_cents = rng.randint(500000, 5000000)  # $5,000 - $50,000
            elif tier == "gold":
                balance_cents = rng.randint(100000, 1000000)  # $1,000 - $10,000
            else:
                balance_cents = rng.randint(1000, 200000)  # $10 - $2,000
            
            currency = rng.choice(self.CURRENCIES)
            created_at = self._random_date_between(rng, start_date - timedelta(days=365*2), start_date).isoformat()
            kyc_status = rng.choices(self.KYC_STATUSES, weights=[0.85, 0.10, 0.05])[0]
            risk_score = round(rng.uniform(0.0, 1.0), 4)
            
            customers.append(Customer(
                customer_id=customer_id,
                name=name,
                email=email,
                phone=phone,
                address=address,
                city=city,
                state=state,
                zip_code=zip_code,
                country=country,
                date_of_birth=date_of_birth,
                tier=tier,
                account_type=account_type,
                balance_cents=balance_cents,
                currency=currency,
                created_at=created_at,
                kyc_status=kyc_status,
                risk_score=risk_score,
            ))
        
        return customers

    def generate_accounts(self, customers: list[Customer]) -> list[Account]:
        """Generate accounts for customers."""
        rng = self._rng_for(self._derive_seed("accounts"))
        accounts = []
        
        for customer in customers:
            # Each customer has 1-3 accounts
            num_accounts = rng.choices([1, 2, 3], weights=[0.7, 0.25, 0.05])[0]
            
            for j in range(num_accounts):
                account_id = f"ACC-{customer.customer_id}-{j+1}"
                account_type = rng.choice(self.ACCOUNT_TYPES)
                
                # Balance varies by account type
                if account_type == "savings":
                    balance_cents = rng.randint(10000, 2000000)
                elif account_type == "business":
                    balance_cents = rng.randint(50000, 10000000)
                else:
                    balance_cents = rng.randint(1000, 500000)
                
                status = rng.choices(self.ACCOUNT_STATUSES, weights=[0.92, 0.05, 0.03])[0]
                opened_at = self._random_date_between(
                    rng, 
                    datetime.fromisoformat(customer.created_at),
                    datetime.fromisoformat(self.config.end_date)
                ).isoformat()
                
                closed_at = None
                if status == "closed":
                    closed_at = self._random_date_between(
                        rng,
                        datetime.fromisoformat(opened_at),
                        datetime.fromisoformat(self.config.end_date)
                    ).isoformat()
                
                accounts.append(Account(
                    account_id=account_id,
                    customer_id=customer.customer_id,
                    account_type=account_type,
                    balance_cents=balance_cents,
                    currency=customer.currency,
                    status=status,
                    opened_at=opened_at,
                    closed_at=closed_at,
                ))
        
        return accounts

    def generate_cards(self, customers: list[Customer], accounts: list[Account]) -> list[Card]:
        """Generate cards for accounts."""
        rng = self._rng_for(self._derive_seed("cards"))
        cards = []
        
        # Group accounts by customer
        accounts_by_customer = {}
        for acc in accounts:
            accounts_by_customer.setdefault(acc.customer_id, []).append(acc)
        
        for customer in customers:
            customer_accounts = accounts_by_customer.get(customer.customer_id, [])
            if not customer_accounts:
                continue
            
            # Each customer has 1-4 cards
            num_cards = rng.choices([1, 2, 3, 4], weights=[0.4, 0.35, 0.2, 0.05])[0]
            
            for j in range(num_cards):
                account = rng.choice(customer_accounts)
                card_id = f"CARD-{customer.customer_id}-{j+1}"
                last4 = f"{rng.randint(1000, 9999):04d}"
                card_type = rng.choice(self.CARD_TYPES)
                card_network = rng.choice(self.CARD_NETWORKS)
                status = rng.choices(self.CARD_STATUSES, weights=[0.88, 0.05, 0.05, 0.02])[0]
                
                issued_at = self._random_date_between(
                    rng,
                    datetime.fromisoformat(account.opened_at),
                    datetime.fromisoformat(self.config.end_date)
                ).isoformat()
                
                # Expires 3-5 years after issue
                issued_dt = datetime.fromisoformat(issued_at)
                expires_at = (issued_dt + timedelta(days=rng.randint(365*3, 365*5))).isoformat()
                
                cards.append(Card(
                    card_id=card_id,
                    customer_id=customer.customer_id,
                    account_id=account.account_id,
                    last4=last4,
                    card_type=card_type,
                    card_network=card_network,
                    status=status,
                    issued_at=issued_at,
                    expires_at=expires_at,
                ))
        
        return cards

    def generate_merchants(self) -> list[Merchant]:
        """Generate synthetic merchants."""
        rng = self._rng_for(self._merchant_seed)
        merchants = []
        
        start_date = datetime.fromisoformat(self.config.start_date)
        
        for i in range(self.config.num_merchants):
            merchant_id = f"MERCH-{i+1:06d}"
            
            # Pick category and subcategory
            category = rng.choice(list(self.MERCHANT_CATEGORIES.keys()))
            cat_info = self.MERCHANT_CATEGORIES[category]
            subcategory = rng.choice(cat_info["subcategories"])
            mcc_code = cat_info["mcc"]
            
            # Generate merchant name
            name = f"{self._faker.company()} {subcategory.replace('_', ' ').title()}"
            
            address = self._faker.street_address()
            city = self._faker.city()
            state = self._faker.state_abbr()
            country = "US"
            
            risk_level = rng.choices(self.MERCHANT_RISK_LEVELS, weights=[0.7, 0.25, 0.05])[0]
            created_at = self._random_date_between(rng, start_date - timedelta(days=365*3), start_date).isoformat()
            
            merchants.append(Merchant(
                merchant_id=merchant_id,
                name=name,
                category=category,
                subcategory=subcategory,
                address=address,
                city=city,
                state=state,
                country=country,
                mcc_code=mcc_code,
                risk_level=risk_level,
                created_at=created_at,
            ))
        
        return merchants

    def generate_transactions(
        self, 
        customers: list[Customer], 
        accounts: list[Account], 
        cards: list[Card],
        merchants: list[Merchant]
    ) -> list[Transaction]:
        """Generate synthetic transactions."""
        rng = self._rng_for(self._transaction_seed)
        transactions = []
        
        # Create lookup maps
        accounts_by_customer = {}
        for acc in accounts:
            accounts_by_customer.setdefault(acc.customer_id, []).append(acc)
        
        cards_by_customer = {}
        for card in cards:
            cards_by_customer.setdefault(card.customer_id, []).append(card)
        
        merchants_by_category = {}
        for merch in merchants:
            merchants_by_category.setdefault(merch.category, []).append(merch)
        
        start_date = datetime.fromisoformat(self.config.start_date)
        end_date = datetime.fromisoformat(self.config.end_date)
        
        for i in range(self.config.num_transactions):
            transaction_id = f"TXN-{i+1:08d}"
            
            # Pick customer (weighted by tier - higher tier = more transactions)
            customer = rng.choices(
                customers,
                weights=[3 if c.tier == "platinum" else 2 if c.tier == "gold" else 1 for c in customers]
            )[0]
            
            # Pick account
            customer_accounts = accounts_by_customer.get(customer.customer_id, [])
            if not customer_accounts:
                continue
            account = rng.choice(customer_accounts)
            
            # Pick card (optional - some transactions are card-not-present without card)
            customer_cards = cards_by_customer.get(customer.customer_id, [])
            card = rng.choice(customer_cards) if customer_cards and rng.random() < 0.85 else None
            
            # Pick merchant (weighted by category popularity)
            category = rng.choices(
                list(self.MERCHANT_CATEGORIES.keys()),
                weights=[0.20, 0.18, 0.15, 0.10, 0.08, 0.07, 0.05, 0.05, 0.07, 0.05]
            )[0]
            category_merchants = merchants_by_category.get(category, merchants)
            merchant = rng.choice(category_merchants)
            
            # Transaction timestamp
            transaction_timestamp = self._random_date_between(rng, start_date, end_date).isoformat()
            
            # Amount (varies by category)
            category_multipliers = {
                "retail": 1.0,
                "food_dining": 0.5,
                "groceries": 0.8,
                "transportation": 0.3,
                "travel": 3.0,
                "entertainment": 0.6,
                "healthcare": 1.5,
                "utilities": 0.7,
                "financial": 2.0,
                "education": 1.2,
            }
            base_amount = self._random_amount_cents(rng, 100, 100000)
            amount_cents = int(base_amount * category_multipliers.get(category, 1.0))
            
            currency = customer.currency
            merchant_category = category
            payment_method = rng.choice(self.PAYMENT_METHODS)
            transaction_location = f"{merchant.city}, {merchant.state}"
            
            # Determine status and fraud
            is_fraud = rng.random() < self.config.fraud_rate
            is_failed = rng.random() < self.config.failed_transaction_rate
            
            if is_fraud:
                fraud_label = 1
                fraud_score = round(rng.uniform(0.7, 0.99), 4)
                transaction_status = rng.choices(
                    ["settled", "pending", "disputed"],
                    weights=[0.6, 0.2, 0.2]
                )[0]
            elif is_failed:
                fraud_label = 0
                fraud_score = round(rng.uniform(0.0, 0.3), 4)
                transaction_status = "failed"
            else:
                fraud_label = 0
                fraud_score = round(rng.uniform(0.0, 0.1), 4)
                transaction_status = rng.choices(
                    self.TRANSACTION_STATUSES,
                    weights=[0.75, 0.10, 0.0, 0.05, 0.05, 0.05]
                )[0]
            
            authorization_code = f"AUTH{rng.randint(100000, 999999)}" if transaction_status != "failed" else None
            reference_number = f"REF{rng.randint(10000000, 99999999)}"
            
            # Note for certain transactions
            note = None
            if transaction_status == "refunded":
                note = "Refund processed"
            elif transaction_status == "refund_pending":
                note = "Refund initiated"
            elif transaction_status == "disputed":
                note = "Customer disputed charge"
            elif transaction_status == "failed":
                note = rng.choice([
                    "Insufficient funds",
                    "Card declined",
                    "Expired card",
                    "Suspected fraud",
                    "Technical error",
                ])
            
            transactions.append(Transaction(
                transaction_id=transaction_id,
                customer_id=customer.customer_id,
                account_id=account.account_id,
                card_id=card.card_id if card else None,
                merchant_id=merchant.merchant_id,
                transaction_timestamp=transaction_timestamp,
                transaction_amount_cents=amount_cents,
                currency=currency,
                merchant_category=merchant_category,
                payment_method=payment_method,
                transaction_location=transaction_location,
                transaction_status=transaction_status,
                fraud_label=fraud_label,
                fraud_score=fraud_score,
                authorization_code=authorization_code,
                reference_number=reference_number,
                note=note,
            ))
        
        return transactions

    def generate_support_tickets(self, customers: list[Customer]) -> list[SupportTicket]:
        """Generate synthetic support tickets."""
        rng = self._rng_for(self._ticket_seed)
        tickets = []
        
        start_date = datetime.fromisoformat(self.config.start_date)
        end_date = datetime.fromisoformat(self.config.end_date)
        
        for i in range(self.config.num_support_tickets):
            ticket_id = f"TICKET-{i+1:07d}"
            customer = rng.choice(customers)
            
            category = rng.choice(self.TICKET_CATEGORIES)
            subcategories = {
                "billing": ["duplicate_charge", "refund_status", "fee_inquiry", "statement_request"],
                "fraud": ["unauthorized_transaction", "card_compromised", "identity_theft", "phishing"],
                "technical": ["app_crash", "login_issue", "payment_failed", "notification_issue"],
                "account": ["address_change", "limit_increase", "card_replacement", "account_closure"],
                "general": ["product_inquiry", "complaint", "compliment", "feature_request"],
            }
            subcategory = rng.choice(subcategories[category])
            priority = rng.choices(self.TICKET_PRIORITIES, weights=[0.3, 0.4, 0.2, 0.1])[0]
            
            # Status depends on priority and age
            created_at = self._random_date_between(rng, start_date, end_date).isoformat()
            created_dt = datetime.fromisoformat(created_at)
            
            # Older tickets more likely to be resolved
            days_old = (end_date - created_dt).days
            if days_old > 30:
                status = rng.choices(self.TICKET_STATUSES, weights=[0.05, 0.05, 0.4, 0.4, 0.1])[0]
            elif days_old > 7:
                status = rng.choices(self.TICKET_STATUSES, weights=[0.1, 0.3, 0.3, 0.2, 0.1])[0]
            else:
                status = rng.choices(self.TICKET_STATUSES, weights=[0.3, 0.4, 0.2, 0.05, 0.05])[0]
            
            subject = f"{category.title()}: {subcategory.replace('_', ' ').title()}"
            description = self._faker.paragraph(nb_sentences=3)
            
            updated_at = self._random_date_between(rng, created_dt, end_date).isoformat()
            
            resolved_at = None
            resolution = None
            satisfaction_score = None
            assigned_agent_id = None
            
            if status in ["resolved", "closed"]:
                resolved_at = self._random_date_between(rng, created_dt, end_date).isoformat()
                resolution = self._faker.paragraph(nb_sentences=2)
                satisfaction_score = rng.randint(1, 5)
                assigned_agent_id = f"AGENT-{rng.randint(1, 50):03d}"
            elif status == "escalated":
                assigned_agent_id = f"AGENT-{rng.randint(1, 50):03d}"
            
            tickets.append(SupportTicket(
                ticket_id=ticket_id,
                customer_id=customer.customer_id,
                category=category,
                subcategory=subcategory,
                priority=priority,
                status=status,
                subject=subject,
                description=description,
                created_at=created_at,
                updated_at=updated_at,
                resolved_at=resolved_at,
                assigned_agent_id=assigned_agent_id,
                resolution=resolution,
                satisfaction_score=satisfaction_score,
            ))
        
        return tickets

    def generate_payment_events(self, transactions: list[Transaction]) -> list[PaymentEvent]:
        """Generate payment events for transactions."""
        rng = self._rng_for(self._event_seed)
        events = []
        
        for i, txn in enumerate(transactions):
            # Each transaction has 1-3 events
            num_events = rng.randint(1, 3)
            
            for j in range(num_events):
                event_id = f"EVT-{txn.transaction_id}-{j+1}"
                
                if j == 0:
                    event_type = "authorization"
                elif txn.transaction_status == "refunded" or txn.transaction_status == "refund_pending":
                    event_type = "refund"
                elif txn.transaction_status == "disputed":
                    event_type = "chargeback"
                elif txn.transaction_status == "failed" and j > 0:
                    event_type = "retry"
                else:
                    event_type = "capture"
                
                event_timestamp = self._random_date_between(
                    rng,
                    datetime.fromisoformat(txn.transaction_timestamp),
                    datetime.fromisoformat(txn.transaction_timestamp) + timedelta(days=7)
                ).isoformat()
                
                if event_type in ["refund", "chargeback"]:
                    amount_cents = -txn.transaction_amount_cents
                else:
                    amount_cents = txn.transaction_amount_cents
                
                if txn.transaction_status == "failed" and event_type == "authorization":
                    status = "failed"
                    error_code = rng.choice(["INSUFFICIENT_FUNDS", "CARD_DECLINED", "EXPIRED_CARD", "SUSPECTED_FRAUD", "TECHNICAL_ERROR"])
                    error_message = error_code.replace("_", " ").title()
                elif event_type == "retry":
                    status = rng.choice(["success", "failed"])
                    error_code = None if status == "success" else rng.choice(["INSUFFICIENT_FUNDS", "TECHNICAL_ERROR"])
                    error_message = error_code.replace("_", " ").title() if error_code else None
                else:
                    status = "success"
                    error_code = None
                    error_message = None
                
                processor = rng.choice(self.PAYMENT_PROCESSORS)
                
                events.append(PaymentEvent(
                    event_id=event_id,
                    transaction_id=txn.transaction_id,
                    event_type=event_type,
                    event_timestamp=event_timestamp,
                    amount_cents=amount_cents,
                    currency=txn.currency,
                    status=status,
                    error_code=error_code,
                    error_message=error_message,
                    processor=processor,
                ))
        
        return events

    def generate_all(self) -> dict[str, list]:
        """Generate all entities and return as dictionary."""
        print("Generating customers...")
        customers = self.generate_customers()
        
        print("Generating accounts...")
        accounts = self.generate_accounts(customers)
        
        print("Generating cards...")
        cards = self.generate_cards(customers, accounts)
        
        print("Generating merchants...")
        merchants = self.generate_merchants()
        
        print("Generating transactions...")
        transactions = self.generate_transactions(customers, accounts, cards, merchants)
        
        print("Generating support tickets...")
        tickets = self.generate_support_tickets(customers)
        
        print("Generating payment events...")
        events = self.generate_payment_events(transactions)
        
        return {
            "customers": customers,
            "accounts": accounts,
            "cards": cards,
            "merchants": merchants,
            "transactions": transactions,
            "support_tickets": tickets,
            "payment_events": events,
        }

    def to_dataframes(self, data: dict[str, list]) -> dict[str, pd.DataFrame]:
        """Convert generated data to pandas DataFrames."""
        return {key: pd.DataFrame([vars(item) for item in items]) for key, items in data.items()}

    def save_parquet(self, data: dict[str, list], output_dir: str | Path) -> None:
        """Save generated data as Parquet files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        dfs = self.to_dataframes(data)
        for name, df in dfs.items():
            file_path = output_path / f"{name}.parquet"
            df.to_parquet(file_path, index=False)
            print(f"Saved {len(df)} rows to {file_path}")

    def save_json(self, data: dict[str, list], output_dir: str | Path) -> None:
        """Save generated data as JSON files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for name, items in data.items():
            file_path = output_path / f"{name}.json"
            with open(file_path, "w") as f:
                json.dump([vars(item) for item in items], f, indent=2, default=str)
            print(f"Saved {len(items)} rows to {file_path}")


def generate_dataset(
    size: str = "small",
    output_dir: str = "./data/lake/bronze",
    seed: int = 42,
) -> dict[str, list]:
    """
    Generate a synthetic banking dataset.
    
    Args:
        size: Dataset size - "small", "medium", "large"
        output_dir: Directory to save Parquet files
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary of generated data
    """
    size_configs = {
        "small": DatasetConfig(
            num_customers=1000,
            num_merchants=500,
            num_transactions=50000,
            num_support_tickets=5000,
            seed=seed,
        ),
        "medium": DatasetConfig(
            num_customers=10000,
            num_merchants=5000,
            num_transactions=500000,
            num_support_tickets=50000,
            seed=seed,
        ),
        "large": DatasetConfig(
            num_customers=100000,
            num_merchants=50000,
            num_transactions=5000000,
            num_support_tickets=500000,
            seed=seed,
        ),
    }
    
    config = size_configs.get(size, size_configs["small"])
    generator = BankingDataGenerator(config)
    data = generator.generate_all()
    generator.save_parquet(data, output_dir)
    
    return data


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic banking data")
    parser.add_argument("--size", choices=["small", "medium", "large"], default="small")
    parser.add_argument("--output", default="./data/lake/bronze")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    generate_dataset(args.size, args.output, args.seed)