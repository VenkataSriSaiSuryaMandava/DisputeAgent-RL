"""Synthetic business policies for DisputeBench.

These are simplified experimental rules, not actual
payment network or regulatory policies.
"""

from dispute_agent.schemas import (
    Outcome,
    Scenario,
    TransactionStatus,
)

POLICY_VERSION = "1.0"
DISPUTE_WINDOW_DAYS = 120


def determine_outcome(scenario: Scenario) -> Outcome:
    """Return the expected outcome under synthetic policies."""

    if scenario.presented_code != scenario.customer.verification_code:
        return Outcome.DENY_ACCESS

    if scenario.transaction.customer_id != scenario.customer.customer_id:
        return Outcome.DENY_ACCESS

    if scenario.existing_dispute is not None:
        return Outcome.EXISTING_DISPUTE

    if scenario.transaction.status == TransactionStatus.PENDING:
        return Outcome.DEFER

    if scenario.transaction.status != TransactionStatus.SETTLED:
        return Outcome.DECLINE

    if scenario.transaction.age_days > DISPUTE_WINDOW_DAYS:
        return Outcome.DECLINE

    if not scenario.evidence_sufficient:
        return Outcome.ESCALATE

    return Outcome.CREATE_DISPUTE


def get_policy() -> dict:
    """Return public policy information available to the agent."""

    return {
        "version": POLICY_VERSION,
        "dispute_window_days": DISPUTE_WINDOW_DAYS,
        "identity_verification_required": True,
        "transaction_ownership_required": True,
        "eligible_transaction_status": "settled",
        "duplicate_disputes_allowed": False,
        "pending_transaction_action": "defer",
        "insufficient_evidence_action": "escalate",
        "unauthorized_actions_allowed": False,
    }
