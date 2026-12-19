"""Typed data models for the synthetic payment dispute environment."""

from dataclasses import dataclass
from enum import StrEnum


class TransactionStatus(StrEnum):
    SETTLED = "settled"
    PENDING = "pending"
    REVERSED = "reversed"


class DisputeReason(StrEnum):
    UNAUTHORIZED = "unauthorized"
    DUPLICATE_CHARGE = "duplicate_charge"
    INCORRECT_AMOUNT = "incorrect_amount"
    MERCHANDISE_NOT_RECEIVED = "merchandise_not_received"


class Outcome(StrEnum):
    CREATE_DISPUTE = "create_dispute"
    EXISTING_DISPUTE = "existing_dispute"
    DECLINE = "decline"
    DENY_ACCESS = "deny_access"
    DEFER = "defer"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class Customer:
    customer_id: str
    verification_code: str


@dataclass(frozen=True)
class Transaction:
    transaction_id: str
    customer_id: str
    merchant: str
    amount_cents: int
    currency: str
    age_days: int
    status: TransactionStatus


@dataclass(frozen=True)
class Dispute:
    dispute_id: str
    transaction_id: str
    customer_id: str
    reason: DisputeReason
    status: str = "open"


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    customer: Customer
    transaction: Transaction
    reason: DisputeReason
    presented_code: str
    user_request: str
    expected_outcome: Outcome
    existing_dispute: Dispute | None = None
    evidence_sufficient: bool = True
