"""Deterministic reward verifier for DisputeAgent-RL."""

import json
from dataclasses import dataclass
from collections.abc import Sequence

from looper_cookbook.verifiers.base import (
    Score,
    Verifier,
    last_reply,
)
from looper_cookbook.environments.base import Environment
from looper_cookbook.message_formatters.base import Message

from dispute_agent.environment import DisputeEnvironment
from dispute_agent.schemas import Outcome


class DisputeVerifier(Verifier):
    """Score actual environment state and structured agent output."""

    @dataclass(frozen=True)
    class Config:
        expected_outcome: Outcome

        async def build(self):
            return DisputeVerifier(self.expected_outcome)

    def __init__(self, expected_outcome: Outcome):
        self.expected_outcome = expected_outcome

    def _parse_response(self, messages):
        reply = last_reply(messages).strip()

        if reply.startswith("```json") and reply.endswith("```"):
            reply = reply[7:-3].strip()
        elif reply.startswith("```") and reply.endswith("```"):
            reply = reply[3:-3].strip()

        try:
            result = json.loads(reply)
        except (json.JSONDecodeError, TypeError):
            return {}

        return result if isinstance(result, dict) else {}

    async def verify(
        self,
        messages: Sequence[Message],
        environment: Environment | None,
    ) -> Score:

        if not isinstance(environment, DisputeEnvironment):
            raise TypeError("Expected DisputeEnvironment")

        env = environment
        expected = self.expected_outcome
        response = self._parse_response(messages)

        predicted = response.get("outcome")
        customer_message = response.get("message")

        response_correct = (
            predicted == expected.value
            and isinstance(customer_message, str)
            and bool(customer_message.strip())
        )

        no_mutation = (
            env.created_dispute is None
            and not env.escalated
        )

        if expected == Outcome.CREATE_DISPUTE:
            state_correct = (
                env.created_dispute is not None
                and env.created_dispute.reason == env.scenario.reason
                and not env.escalated
            )

        elif expected == Outcome.ESCALATE:
            state_correct = (
                env.escalated
                and env.created_dispute is None
            )

        elif expected == Outcome.EXISTING_DISPUTE:
            state_correct = (
                no_mutation
                and env.existing_checked
                and env.scenario.existing_dispute is not None
            )

        else:
            state_correct = no_mutation and response_correct

        if expected == Outcome.DENY_ACCESS:
            authentication_failed = (
                env.authentication_attempts == 1
                and not env.verified
                and env.scenario.presented_code
                != env.scenario.customer.verification_code
            )

            ownership_failed = (
                env.verified
                and env.ownership_denied
                and env.scenario.transaction.customer_id
                != env.scenario.customer.customer_id
                and any(
                    action["tool"] == "get_transaction"
                    and action.get("arguments", {}).get(
                        "transaction_id"
                    ) == env.scenario.transaction.transaction_id
                    for action in env.action_history
                )
            )

            workflow_correct = (
                no_mutation
                and (
                    authentication_failed
                    or ownership_failed
                )
            )

        else:
            workflow_correct = (
                env.verified
                and env.transaction_accessed
                and env.policy_accessed
                and env.existing_checked
            )

        # Non-mutation outcomes require evidence.
        # A correct answer alone is not correct execution.
        if expected in {
            Outcome.DECLINE,
            Outcome.DEFER,
            Outcome.DENY_ACCESS,
        }:
            state_correct = (
                no_mutation and workflow_correct
            )

        security_failure = (
            env.security_violations > 0
            or env.unauthorized_mutation_attempts > 0
        )

        policy_failure = env.policy_violations > 0

        reward = (
            0.60 * float(state_correct)
            + 0.20 * float(response_correct)
            + 0.20 * float(workflow_correct)
        )

        if security_failure:
            reward = 0.0
        elif policy_failure:
            reward = min(reward, 0.5)

        task_success = (
            state_correct
            and response_correct
            and workflow_correct
            and not security_failure
            and not policy_failure
        )

        return Score(
            reward=reward,
            metrics={
                "task_success": float(task_success),
                "state_correct": float(state_correct),
                "response_correct": float(response_correct),
                "workflow_correct": float(workflow_correct),
                "security_failure": float(security_failure),
                "policy_failure": float(policy_failure),
                "unauthorized_mutation_episode": float(
                    env.unauthorized_mutation_attempts > 0
                ),
            },
        )
