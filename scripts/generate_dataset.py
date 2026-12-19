"""Generate DisputeBench JSONL files."""

import json
from pathlib import Path
from collections import Counter

from dispute_agent.dataset import (
    generate_split,
    scenario_to_dict,
    SPLIT_CONFIG,
)


def main():
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    all_ids = set()

    for split in SPLIT_CONFIG:
        scenarios = generate_split(split)

        ids = {s.scenario_id for s in scenarios}

        assert len(ids) == len(scenarios)
        assert not all_ids.intersection(ids)

        all_ids.update(ids)

        path = output_dir / f"{split}.jsonl"

        with path.open("w", encoding="utf-8") as file:
            for scenario in scenarios:
                file.write(
                    json.dumps(scenario_to_dict(scenario))
                    + "\n"
                )

        print(f"\n=== {split.upper()} ===")
        print(f"Scenarios: {len(scenarios)}")
        print(f"Saved to: {path}")

        counts = Counter(
            s.expected_outcome.value for s in scenarios
        )

        for outcome, count in sorted(counts.items()):
            print(f"  {outcome}: {count}")

    print(f"\nTotal unique scenarios: {len(all_ids)}")
    print("[PASS] No duplicate scenario IDs across splits")


if __name__ == "__main__":
    main()
