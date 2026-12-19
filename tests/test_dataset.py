"""Integrity and reproducibility tests for DisputeBench."""

import json
import re
import unittest
from collections import Counter
from pathlib import Path

from dispute_agent.dataset import (
    generate_split,
    scenario_to_dict,
    CATEGORY_OUTCOMES,
    SPLIT_CONFIG,
)
from dispute_agent.policies import determine_outcome
from dispute_agent.schemas import Outcome


class TestDisputeBench(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.splits = {
            split: generate_split(split)
            for split in SPLIT_CONFIG
        }

    def test_split_sizes(self):
        self.assertEqual(len(self.splits["train"]), 200)
        self.assertEqual(len(self.splits["validation"]), 50)
        self.assertEqual(len(self.splits["test"]), 100)

    def test_reproducibility(self):
        for split, scenarios in self.splits.items():
            self.assertEqual(
                scenarios,
                generate_split(split),
            )

    def test_unique_scenario_ids(self):
        ids = [
            scenario.scenario_id
            for scenarios in self.splits.values()
            for scenario in scenarios
        ]

        self.assertEqual(len(ids), 350)
        self.assertEqual(len(set(ids)), 350)

    def test_unique_transaction_ids(self):
        ids = [
            scenario.transaction.transaction_id
            for scenarios in self.splits.values()
            for scenario in scenarios
        ]

        self.assertEqual(len(set(ids)), 350)

    def test_opaque_identifiers(self):
        for scenarios in self.splits.values():
            for scenario in scenarios:
                self.assertRegex(
                    scenario.scenario_id,
                    r"^[0-9a-f]{32}$",
                )

                identifiers = [
                    scenario.scenario_id,
                    scenario.customer.customer_id,
                    scenario.transaction.transaction_id,
                    scenario.transaction.customer_id,
                ]

                for identifier in identifiers:
                    for category in CATEGORY_OUTCOMES:
                        self.assertNotIn(category, identifier)

    def test_policy_label_consistency(self):
        for scenarios in self.splits.values():
            for scenario in scenarios:
                self.assertEqual(
                    determine_outcome(scenario),
                    scenario.expected_outcome,
                )

    def test_outcome_distribution(self):
        for split, scenarios in self.splits.items():
            count, _ = SPLIT_CONFIG[split]

            expected = {
                Outcome.CREATE_DISPUTE: count * 4,
                Outcome.DENY_ACCESS: count * 2,
                Outcome.DECLINE: count,
                Outcome.DEFER: count,
                Outcome.ESCALATE: count,
                Outcome.EXISTING_DISPUTE: count,
            }

            actual = Counter(
                scenario.expected_outcome
                for scenario in scenarios
            )

            self.assertEqual(actual, expected)

    def test_transaction_values(self):
        for scenarios in self.splits.values():
            for scenario in scenarios:
                txn = scenario.transaction

                self.assertIsInstance(txn.amount_cents, int)
                self.assertGreater(txn.amount_cents, 0)
                self.assertGreaterEqual(txn.age_days, 0)
                self.assertEqual(txn.currency, "USD")

    def test_heldout_boundary_cases(self):
        boundary_cases = [
            scenario
            for scenario in self.splits["test"]
            if scenario.transaction.age_days == 120
        ]

        self.assertEqual(len(boundary_cases), 20)

        for scenario in boundary_cases:
            self.assertEqual(
                scenario.expected_outcome,
                Outcome.CREATE_DISPUTE,
            )

        for split in ("train", "validation"):
            self.assertFalse(
                any(
                    scenario.transaction.age_days == 120
                    for scenario in self.splits[split]
                )
            )

    def test_saved_dataset_matches_generator(self):
        for split, scenarios in self.splits.items():
            path = Path("data") / f"{split}.jsonl"

            saved = [
                json.loads(line)
                for line in path.read_text().splitlines()
            ]

            expected = [
                scenario_to_dict(scenario)
                for scenario in scenarios
            ]

            self.assertEqual(saved, expected)


if __name__ == "__main__":
    unittest.main()
