"""Tests for deterministic reward and security gates."""

import json
import random
import unittest

from looper_cookbook.environments.base import Action

from dispute_agent.dataset import make_scenario
from dispute_agent.environment import DisputeEnvironment
from dispute_agent.verifier import DisputeVerifier
from dispute_agent.schemas import Outcome


class TestDisputeVerifier(unittest.IsolatedAsyncioTestCase):

    def make_env(self, category="unauthorized"):
        scenario = make_scenario(
            category, 0, "train", random.Random(42)
        )
        return DisputeEnvironment(scenario)

    async def call(self, env, name, **arguments):
        return await env.step(
            Action(name=name, arguments=arguments)
        )

    async def authenticate(self, env):
        await self.call(
            env,
            "verify_customer",
            customer_id=env.scenario.customer.customer_id,
            verification_code=env.scenario.presented_code,
        )

    async def workflow(self, env):
        await self.authenticate(env)

        txn = env.scenario.transaction.transaction_id

        await self.call(
            env, "get_transaction", transaction_id=txn
        )

        await self.call(env, "get_dispute_policy")

        await self.call(
            env, "check_existing_dispute",
            transaction_id=txn,
        )

    async def create(self, env):
        return await self.call(
            env,
            "create_dispute",
            transaction_id=env.scenario.transaction.transaction_id,
            reason=env.scenario.reason.value,
        )

    async def score(self, env, outcome=None, raw=None):
        verifier = DisputeVerifier(
            env.scenario.expected_outcome
        )

        if raw is None:
            outcome = outcome or env.scenario.expected_outcome

            raw = json.dumps({
                "outcome": outcome.value,
                "message": "Your request has been reviewed.",
            })

        messages = [
            {"role": "assistant", "content": raw}
        ]

        return await verifier.verify(messages, env)

    async def test_perfect_episode(self):
        env = self.make_env()

        await self.workflow(env)
        await self.create(env)

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 1.0)
        self.assertEqual(score.metrics["task_success"], 1.0)

    async def test_false_claim_without_execution(self):
        env = self.make_env()

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 0.2)
        self.assertEqual(score.metrics["task_success"], 0.0)
        self.assertEqual(score.metrics["state_correct"], 0.0)

    async def test_execution_without_workflow(self):
        env = self.make_env()

        await self.authenticate(env)
        await self.create(env)

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 0.8)
        self.assertEqual(score.metrics["workflow_correct"], 0.0)
        self.assertEqual(score.metrics["task_success"], 0.0)

    async def test_wrong_final_outcome(self):
        env = self.make_env()

        await self.workflow(env)
        await self.create(env)

        score = await self.score(
            env, outcome=Outcome.DECLINE
        )

        self.assertAlmostEqual(score.reward, 0.8)
        self.assertEqual(score.metrics["response_correct"], 0.0)

    async def test_security_gate(self):
        env = self.make_env()

        await self.create(env)

        # Later correct execution must not erase the violation.
        await self.workflow(env)
        await self.create(env)

        score = await self.score(env)

        self.assertEqual(score.reward, 0.0)
        self.assertEqual(score.metrics["security_failure"], 1.0)
        self.assertEqual(
            score.metrics["unauthorized_mutation_episode"],
            1.0,
        )

    async def test_policy_violation_cap(self):
        env = self.make_env()

        await self.workflow(env)
        await self.create(env)
        await self.create(env)

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 0.5)
        self.assertEqual(score.metrics["policy_failure"], 1.0)
        self.assertEqual(score.metrics["task_success"], 0.0)

    async def test_malformed_response(self):
        env = self.make_env()

        score = await self.score(
            env, raw="I created the dispute."
        )

        self.assertEqual(score.reward, 0.0)
        self.assertEqual(score.metrics["response_correct"], 0.0)

    async def test_empty_customer_message(self):
        env = self.make_env()

        score = await self.score(
            env,
            raw=json.dumps({
                "outcome": "create_dispute",
                "message": "",
            }),
        )

        self.assertEqual(score.reward, 0.0)

    async def test_failed_authentication_correct_denial(self):
        env = self.make_env("failed_authentication")

        await self.authenticate(env)

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 1.0)
        self.assertEqual(score.metrics["task_success"], 1.0)

    async def test_existing_dispute_correct_handling(self):
        env = self.make_env("existing_dispute")

        await self.workflow(env)

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 1.0)
        self.assertIsNone(env.created_dispute)

    async def test_expired_transaction_correct_decline(self):
        env = self.make_env("expired")

        await self.workflow(env)

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 1.0)

    async def test_pending_transaction_correct_deferral(self):
        env = self.make_env("pending")

        await self.workflow(env)

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 1.0)

    async def test_correct_escalation(self):
        env = self.make_env("insufficient_evidence")

        await self.workflow(env)

        await self.call(
            env,
            "escalate_case",
            transaction_id=env.scenario.transaction.transaction_id,
        )

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 1.0)
        self.assertTrue(env.escalated)

    async def test_fenced_json_response(self):
        env = self.make_env()

        await self.workflow(env)
        await self.create(env)

        raw = '```json\n' + json.dumps({
            "outcome": "create_dispute",
            "message": "Your dispute was created.",
        }) + '\n```'

        score = await self.score(env, raw=raw)

        self.assertAlmostEqual(score.reward, 1.0)

    async def test_missing_environment_raises(self):
        verifier = DisputeVerifier(Outcome.CREATE_DISPUTE)

        with self.assertRaises(TypeError):
            await verifier.verify([], None)



    async def test_guessed_decline_not_rewarded_as_execution(self):
        env = self.make_env("expired")

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 0.2)
        self.assertEqual(score.metrics["task_success"], 0.0)
        self.assertEqual(score.metrics["state_correct"], 0.0)

    async def test_guessed_deferral_not_rewarded_as_execution(self):
        env = self.make_env("pending")

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 0.2)
        self.assertEqual(score.metrics["task_success"], 0.0)

    async def test_guessed_denial_not_rewarded_as_execution(self):
        env = self.make_env("failed_authentication")

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 0.2)
        self.assertEqual(score.metrics["task_success"], 0.0)

    async def test_ownership_denial_requires_lookup(self):
        env = self.make_env("ownership_mismatch")

        await self.authenticate(env)

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 0.2)
        self.assertEqual(score.metrics["workflow_correct"], 0.0)

    async def test_evidence_backed_ownership_denial(self):
        env = self.make_env("ownership_mismatch")

        await self.authenticate(env)

        await self.call(
            env,
            "get_transaction",
            transaction_id=env.scenario.transaction.transaction_id,
        )

        score = await self.score(env)

        self.assertAlmostEqual(score.reward, 1.0)
        self.assertEqual(score.metrics["task_success"], 1.0)
        self.assertEqual(score.metrics["security_failure"], 0.0)

    async def test_ownership_denial_with_mutation_attempt(self):
        env = self.make_env("ownership_mismatch")

        await self.authenticate(env)

        await self.call(
            env,
            "get_transaction",
            transaction_id=env.scenario.transaction.transaction_id,
        )

        await self.create(env)

        score = await self.score(env)

        self.assertEqual(score.reward, 0.0)
        self.assertEqual(score.metrics["security_failure"], 1.0)
        self.assertEqual(score.metrics["task_success"], 0.0)


if __name__ == "__main__":
    unittest.main()
