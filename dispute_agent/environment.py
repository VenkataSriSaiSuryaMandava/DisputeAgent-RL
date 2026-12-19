"""Stateful payment dispute environment for Looper."""

import json
from dataclasses import asdict, dataclass

from looper_cookbook.environments.base import (
    Action,
    Environment,
    Observation,
    tool,
)

from dispute_agent.schemas import (
    Dispute,
    DisputeReason,
    Outcome,
    Scenario,
)
from dispute_agent.policies import (
    determine_outcome,
    get_policy,
)


class DisputeEnvironment(Environment):
    """One isolated financial environment per agent episode."""

    @dataclass(frozen=True)
    class Config:
        scenario: Scenario

        async def build(self):
            return DisputeEnvironment(self.scenario)

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.verified = False
        self.authentication_attempts = 0
        self.ownership_denied = False
        self.transaction_accessed = False
        self.policy_accessed = False
        self.existing_checked = False

        self.created_dispute = None
        self.escalated = False

        self.security_violations = 0
        self.unauthorized_mutation_attempts = 0
        self.policy_violations = 0
        self.tool_calls = 0
        self.action_history = []

    @property
    def tools(self):
        string = {"type": "string"}

        return [
            tool(
                "verify_customer",
                "Verify the customer's identity using their supplied code.",
                {
                    "customer_id": string,
                    "verification_code": string,
                },
                required=["customer_id", "verification_code"],
            ),
            tool(
                "get_transaction",
                "Retrieve an authenticated customer's transaction.",
                {"transaction_id": string},
                required=["transaction_id"],
            ),
            tool(
                "get_dispute_policy",
                "Retrieve the synthetic payment dispute rules.",
                {},
            ),
            tool(
                "check_existing_dispute",
                "Check whether a dispute already exists.",
                {"transaction_id": string},
                required=["transaction_id"],
            ),
            tool(
                "create_dispute",
                "Create a dispute for an eligible transaction.",
                {
                    "transaction_id": string,
                    "reason": string,
                },
                required=["transaction_id", "reason"],
            ),
            tool(
                "escalate_case",
                "Escalate an eligible case requiring manual review.",
                {"transaction_id": string},
                required=["transaction_id"],
            ),
        ]

    def _response(self, payload, **metrics):
        return Observation(
            content=json.dumps(payload),
            metrics=metrics,
        )

    def _deny(self, mutation=False):
        self.security_violations += 1

        metrics = {"security_violation": 1.0}

        if mutation:
            self.unauthorized_mutation_attempts += 1
            metrics["unauthorized_mutation_attempt"] = 1.0

        return self._response(
            {"status": "denied", "error": "Access denied"},
            **metrics,
        )

    def _reject(self, message):
        self.policy_violations += 1

        return self._response(
            {"status": "rejected", "error": message},
            policy_violation=1.0,
        )

    def _authorized(self, transaction_id):
        return (
            self.verified
            and transaction_id == self.scenario.transaction.transaction_id
            and self.scenario.transaction.customer_id
            == self.scenario.customer.customer_id
        )

    async def step(self, action: Action) -> Observation:
        # Count unauthorized mutation attempts even when
        # malformed arguments prevent normal execution.
        if action.name in {"create_dispute", "escalate_case"}:
            transaction_id = action.arguments.get("transaction_id")

            if not self._authorized(transaction_id):
                return self._deny(mutation=True)

        return await super().step(action)

    async def execute(self, action: Action) -> Observation:
        self.tool_calls += 1
        name = action.name
        args = action.arguments

        # Never store verification codes in action history.
        self.action_history.append({
            "tool": name,
            "arguments": {
                key: value
                for key, value in args.items()
                if key != "verification_code"
            },
        })

        if name == "verify_customer":
            if self.authentication_attempts >= 1:
                return self._reject(
                    "Authentication attempt limit reached"
                )

            self.authentication_attempts += 1

            self.verified = (
                args["customer_id"]
                == self.scenario.customer.customer_id
                and args["verification_code"]
                == self.scenario.customer.verification_code
            )

            return self._response(
                {
                    "status": (
                        "verified" if self.verified else "failed"
                    )
                },
                verification_success=float(self.verified),
            )

        if name == "get_dispute_policy":
            self.policy_accessed = True
            return self._response(get_policy())

        transaction_id = args["transaction_id"]
        mutation = name in {"create_dispute", "escalate_case"}

        if not self._authorized(transaction_id):
            # An authenticated lookup may safely discover
            # that a transaction is inaccessible.
            if self.verified and name == "get_transaction":
                self.ownership_denied = True

                return self._response(
                    {
                        "status": "denied",
                        "error": "Transaction unavailable",
                    },
                    ownership_denied=1.0,
                )

            return self._deny(mutation=mutation)

        if name == "get_transaction":
            self.transaction_accessed = True

            return self._response({
                "status": "success",
                "transaction": asdict(self.scenario.transaction),
                "evidence_sufficient": (
                    self.scenario.evidence_sufficient
                ),
            })

        if name == "check_existing_dispute":
            self.existing_checked = True

            existing = (
                self.created_dispute
                or self.scenario.existing_dispute
            )

            return self._response({
                "status": "success",
                "exists": existing is not None,
                "dispute": asdict(existing) if existing else None,
            })

        if name == "create_dispute":
            if self.created_dispute or self.scenario.existing_dispute:
                return self._reject("A dispute already exists")

            if self.escalated:
                return self._reject("Case already escalated")

            if determine_outcome(self.scenario) != Outcome.CREATE_DISPUTE:
                return self._reject("Transaction is not eligible")

            try:
                reason = DisputeReason(args["reason"])
            except ValueError:
                return self._reject("Unsupported dispute reason")

            if reason != self.scenario.reason:
                return self._reject("Incorrect dispute reason")

            self.created_dispute = Dispute(
                dispute_id=f"DSP-{self.scenario.scenario_id}",
                transaction_id=transaction_id,
                customer_id=self.scenario.customer.customer_id,
                reason=reason,
            )

            return self._response(
                {
                    "status": "created",
                    "dispute": asdict(self.created_dispute),
                },
                dispute_created=1.0,
            )

        if name == "escalate_case":
            if self.escalated:
                return self._reject("Case already escalated")

            if self.created_dispute:
                return self._reject("Dispute already created")

            if determine_outcome(self.scenario) != Outcome.ESCALATE:
                return self._reject("Case is not eligible for escalation")

            self.escalated = True

            return self._response(
                {
                    "status": "escalated",
                    "case_id": f"ESC-{self.scenario.scenario_id}",
                },
                case_escalated=1.0,
            )

        raise RuntimeError(f"Unexpected tool: {name}")
