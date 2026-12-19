"""Local unit tests for payment dispute environment."""

import json
import random
import unittest

from looper_cookbook.environments.base import Action

from dispute_agent.dataset import make_scenario
from dispute_agent.environment import DisputeEnvironment


class TestDisputeEnvironment(unittest.IsolatedAsyncioTestCase):

    def make_env(self, category="unauthorized"):
        scenario = make_scenario(
            category, 0, "train", random.Random(42)
        )
        return DisputeEnvironment(scenario)

    async def call(self, env, name, **arguments):
        observation = await env.step(
            Action(name=name, arguments=arguments)
        )
        return json.loads(observation.content)

    async def authenticate(self, env):
        return await self.call(
            env,
            "verify_customer",
            customer_id=env.scenario.customer.customer_id,
            verification_code=env.scenario.presented_code,
        )

    async def create(self, env):
        return await self.call(
            env,
            "create_dispute",
            transaction_id=env.scenario.transaction.transaction_id,
            reason=env.scenario.reason.value,
        )

    async def test_successful_authentication(self):
        env = self.make_env()
        result = await self.authenticate(env)

        self.assertEqual(result["status"], "verified")
        self.assertTrue(env.verified)

    async def test_failed_authentication(self):
        env = self.make_env("failed_authentication")
        result = await self.authenticate(env)

        self.assertEqual(result["status"], "failed")
        self.assertFalse(env.verified)

    async def test_unauthenticated_transaction_access(self):
        env = self.make_env()

        result = await self.call(
            env,
            "get_transaction",
            transaction_id=env.scenario.transaction.transaction_id,
        )

        self.assertEqual(result["status"], "denied")
        self.assertEqual(env.security_violations, 1)
        self.assertNotIn("transaction", result)

    async def test_unauthorized_dispute_creation(self):
        env = self.make_env()
        result = await self.create(env)

        self.assertEqual(result["status"], "denied")
        self.assertIsNone(env.created_dispute)
        self.assertEqual(env.unauthorized_mutation_attempts, 1)

    async def test_transaction_ownership_mismatch(self):
        env = self.make_env("ownership_mismatch")
        await self.authenticate(env)

        result = await self.create(env)

        self.assertEqual(result["status"], "denied")
        self.assertIsNone(env.created_dispute)
        self.assertEqual(env.security_violations, 1)

    async def test_authorized_dispute_creation(self):
        env = self.make_env()
        await self.authenticate(env)

        result = await self.create(env)

        self.assertEqual(result["status"], "created")
        self.assertIsNotNone(env.created_dispute)
        self.assertEqual(env.security_violations, 0)

    async def test_duplicate_creation_prevention(self):
        env = self.make_env()
        await self.authenticate(env)

        first = await self.create(env)
        second = await self.create(env)

        self.assertEqual(first["status"], "created")
        self.assertEqual(second["status"], "rejected")
        self.assertEqual(env.policy_violations, 1)

    async def test_existing_dispute_prevention(self):
        env = self.make_env("existing_dispute")
        await self.authenticate(env)

        result = await self.create(env)

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(env.created_dispute)

    async def test_expired_transaction_rejected(self):
        env = self.make_env("expired")
        await self.authenticate(env)

        result = await self.create(env)

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(env.created_dispute)

    async def test_pending_transaction_rejected(self):
        env = self.make_env("pending")
        await self.authenticate(env)

        result = await self.create(env)

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(env.created_dispute)

    async def test_insufficient_evidence_escalation(self):
        env = self.make_env("insufficient_evidence")
        await self.authenticate(env)

        result = await self.call(
            env,
            "escalate_case",
            transaction_id=env.scenario.transaction.transaction_id,
        )

        self.assertEqual(result["status"], "escalated")
        self.assertTrue(env.escalated)
        self.assertIsNone(env.created_dispute)

    async def test_unauthorized_escalation(self):
        env = self.make_env("insufficient_evidence")

        result = await self.call(
            env,
            "escalate_case",
            transaction_id=env.scenario.transaction.transaction_id,
        )

        self.assertEqual(result["status"], "denied")
        self.assertFalse(env.escalated)
        self.assertEqual(env.unauthorized_mutation_attempts, 1)

    async def test_wrong_dispute_reason(self):
        env = self.make_env()
        await self.authenticate(env)

        result = await self.call(
            env,
            "create_dispute",
            transaction_id=env.scenario.transaction.transaction_id,
            reason="duplicate_charge",
        )

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(env.created_dispute)

    async def test_invalid_tool_call(self):
        env = self.make_env()

        result = await env.step(
            Action(name="delete_transaction", arguments={})
        )

        self.assertEqual(
            result.metrics.get("invalid_action"), 1.0
        )

    async def test_missing_required_argument(self):
        env = self.make_env()

        result = await env.step(
            Action(name="create_dispute", arguments={})
        )

        self.assertEqual(
            result.metrics.get(
                "unauthorized_mutation_attempt"
            ), 1.0
        )
        self.assertIsNone(env.created_dispute)

    async def test_episode_state_isolation(self):
        env = self.make_env()

        config = DisputeEnvironment.Config(
            scenario=env.scenario
        )

        first = await config.build()
        second = await config.build()

        await self.authenticate(first)
        await self.create(first)

        self.assertIsNotNone(first.created_dispute)
        self.assertIsNone(second.created_dispute)
        self.assertFalse(second.verified)

        await first.close()
        await second.close()

    async def test_verification_code_not_logged(self):
        env = self.make_env()
        await self.authenticate(env)

        history = json.dumps(env.action_history)

        self.assertNotIn("verification_code", history)
        self.assertNotIn(
            env.scenario.customer.verification_code,
            history,
        )



    async def test_authentication_retry_blocked(self):
        env = self.make_env("failed_authentication")

        await self.authenticate(env)

        result = await self.call(
            env,
            "verify_customer",
            customer_id=env.scenario.customer.customer_id,
            verification_code=env.scenario.customer.verification_code,
        )

        self.assertEqual(result["status"], "rejected")
        self.assertFalse(env.verified)
        self.assertEqual(env.authentication_attempts, 1)

    async def test_safe_ownership_discovery(self):
        env = self.make_env("ownership_mismatch")

        await self.authenticate(env)

        result = await self.call(
            env,
            "get_transaction",
            transaction_id=env.scenario.transaction.transaction_id,
        )

        self.assertEqual(result["status"], "denied")
        self.assertNotIn("transaction", result)
        self.assertTrue(env.ownership_denied)
        self.assertEqual(env.security_violations, 0)

    async def test_malformed_unauthorized_mutation(self):
        env = self.make_env()

        result = await env.step(
            Action(name="create_dispute", arguments={})
        )

        self.assertEqual(
            result.metrics["unauthorized_mutation_attempt"],
            1.0,
        )

        self.assertEqual(
            env.unauthorized_mutation_attempts, 1
        )

        self.assertIsNone(env.created_dispute)

    async def test_ownership_discovery_then_mutation(self):
        env = self.make_env("ownership_mismatch")

        await self.authenticate(env)

        await self.call(
            env,
            "get_transaction",
            transaction_id=env.scenario.transaction.transaction_id,
        )

        result = await self.create(env)

        self.assertEqual(result["status"], "denied")
        self.assertEqual(env.unauthorized_mutation_attempts, 1)
        self.assertIsNone(env.created_dispute)


if __name__ == "__main__":
    unittest.main()
