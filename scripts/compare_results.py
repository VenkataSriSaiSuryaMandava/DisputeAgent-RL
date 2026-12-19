"""Compare baseline and trained DisputeBench evaluations."""

import argparse
import json
from pathlib import Path


METRICS = {
    "mean_reward": "Mean reward",
    "task_success_rate": "Task success rate",
    "state_correct_rate": "State correctness",
    "response_correct_rate": "Response correctness",
    "workflow_correct_rate": "Workflow correctness",
    "security_failure_rate": "Security failure rate",
    "policy_failure_rate": "Policy failure rate",
    "unauthorized_mutation_rate": "Unauthorized mutation rate",
    "truncation_rate": "Truncation rate",
    "mean_turns": "Mean turns",
    "mean_sampled_tokens": "Mean sampled tokens",
}


def load_evaluation(directory):

    directory = Path(directory)

    summary = json.loads(
        (directory / "summary.json").read_text()
    )

    episodes = [
        json.loads(line)
        for line in (
            directory / "episodes.jsonl"
        ).read_text().splitlines()
        if line.strip()
    ]

    return summary, episodes


def main(args):

    baseline, base_rows = load_evaluation(args.baseline)
    trained, trained_rows = load_evaluation(args.trained)

    if not baseline["complete"] or not trained["complete"]:
        raise ValueError("Both evaluations must be complete")

    if baseline["split"] != trained["split"]:
        raise ValueError("Dataset split mismatch")

    if baseline["model"] != trained["model"]:
        raise ValueError("Base model mismatch")

    for key in (
        "fingerprints",
        "evaluation_temperature",
        "max_turn_tokens",
        "max_seq_len",
        "enable_thinking",
    ):
        if key not in baseline or key not in trained:
            raise ValueError(f"Missing experiment metadata: {key}")

        if baseline[key] != trained[key]:
            raise ValueError(f"Experiment configuration mismatch: {key}")

    base_ids = {r["scenario_id"] for r in base_rows}
    trained_ids = {r["scenario_id"] for r in trained_rows}

    if base_ids != trained_ids:
        raise ValueError("Evaluation scenario mismatch")

    if len(base_ids) != len(base_rows):
        raise ValueError("Duplicate baseline scenario IDs")

    if len(trained_ids) != len(trained_rows):
        raise ValueError("Duplicate trained scenario IDs")

    comparison = {}

    lines = [
        "# DisputeBench Results",
        "",
        f"Evaluated scenarios: {len(base_ids)}",
        "",
        "| Metric | Baseline | Trained | Change |",
        "|---|---:|---:|---:|",
    ]

    for key, label in METRICS.items():

        before = baseline[key]
        after = trained[key]
        delta = after - before

        comparison[key] = {
            "baseline": before,
            "trained": after,
            "delta": delta,
        }

        if key.endswith("_rate"):
            lines.append(
                f"| {label} | {before:.1%} | "
                f"{after:.1%} | {delta * 100:+.1f} pp |"
            )
        else:
            lines.append(
                f"| {label} | {before:.3f} | "
                f"{after:.3f} | {delta:+.3f} |"
            )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    (output / "comparison.json").write_text(
        json.dumps(comparison, indent=2)
    )

    report = "\n".join(lines) + "\n"

    (output / "comparison.md").write_text(report)

    print(report)
    print(f"Comparison saved: {output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--baseline", required=True)
    parser.add_argument("--trained", required=True)
    parser.add_argument("--output", required=True)

    main(parser.parse_args())
