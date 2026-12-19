"""Evaluate base or trained models on DisputeBench."""

import argparse
import hashlib
import asyncio
import json
import os
import time

from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from looper_sdk import (
    ServiceClient,
    SamplerConfig,
    SamplingParams,
)

from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.message_formatters.models import message_formatter

from dispute_agent.config import (
    MODEL,
    MAX_SEQ_LEN,
    MAX_TURN_TOKENS,
    EVAL_TEMPERATURE,
)

from dispute_agent.tasks import build_tasks


def summarize(results):

    if not results:
        return {"episodes": 0}

    n = len(results)

    def metric_mean(name):
        return sum(
            r["metrics"].get(name, 0)
            for r in results
        ) / n

    grouped = defaultdict(list)

    for result in results:
        grouped[result["expected_outcome"]].append(result)

    by_outcome = {}

    for outcome, rows in sorted(grouped.items()):
        by_outcome[outcome] = {
            "episodes": len(rows),
            "mean_reward": sum(
                r["reward"] for r in rows
            ) / len(rows),
            "task_success_rate": sum(
                r["metrics"].get("task_success", 0)
                for r in rows
            ) / len(rows),
        }

    return {
        "episodes": n,
        "mean_reward": sum(
            r["reward"] for r in results
        ) / n,
        "task_success_rate": metric_mean("task_success"),
        "state_correct_rate": metric_mean("state_correct"),
        "response_correct_rate": metric_mean("response_correct"),
        "workflow_correct_rate": metric_mean("workflow_correct"),
        "security_failure_rate": sum(
            r["security_violations"] > 0
            for r in results
        ) / n,
        "policy_failure_rate": sum(
            r["policy_violations"] > 0
            for r in results
        ) / n,
        "unauthorized_mutation_rate": sum(
            r["unauthorized_mutation_attempts"] > 0
            for r in results
        ) / n,
        "unauthorized_mutation_attempts": sum(
            r["unauthorized_mutation_attempts"]
            for r in results
        ),
        "invalid_actions": sum(
            r["metrics"].get("invalid_action", 0)
            for r in results
        ),
        "truncation_rate": metric_mean("truncated"),
        "no_answer_rate": metric_mean("no_answer"),
        "mean_turns": metric_mean("turns"),
        "mean_sampled_tokens": metric_mean("sampled_tokens"),
        "mean_episode_seconds": sum(
            r["elapsed_seconds"] for r in results
        ) / n,
        "by_outcome": by_outcome,
    }


def select_tasks(args):

    tasks = build_tasks(args.split)

    if args.diagnostic:

        selected = {}

        for task in tasks:
            scenario = task.environment.scenario
            outcome = scenario.expected_outcome.value

            if outcome == "deny_access":

                if scenario.presented_code != (
                    scenario.customer.verification_code
                ):
                    key = "failed_authentication"
                else:
                    key = "ownership_mismatch"

            else:
                key = outcome

            selected.setdefault(key, task)

        keys = (
            "create_dispute",
            "failed_authentication",
            "ownership_mismatch",
        )

        tasks = [selected[key] for key in keys]

    if args.limit is not None:
        tasks = tasks[:args.limit]

    return tasks


async def evaluate_one(
    task,
    runtime,
    sampler,
    semaphore,
):

    async with semaphore:

        started = time.monotonic()

        scenario = task.environment.scenario
        session = await task.build(runtime)

        try:

            episode = await session.run(sampler)
            env = session.environment

            final_response = next(
                (
                    message.get("content", "")
                    for message in reversed(episode.messages)
                    if message.get("role") == "assistant"
                ),
                "",
            )

            return {
                "scenario_id": scenario.scenario_id,
                "expected_outcome":
                    scenario.expected_outcome.value,
                "reward": episode.reward,
                "stop_reason": str(episode.stop_reason),
                "metrics": dict(episode.metrics),
                "final_response": final_response,
                "messages": list(episode.messages),
                "tool_history": env.action_history,
                "security_violations":
                    env.security_violations,
                "policy_violations":
                    env.policy_violations,
                "unauthorized_mutation_attempts":
                    env.unauthorized_mutation_attempts,
                "elapsed_seconds": round(
                    time.monotonic() - started, 3
                ),
            }

        finally:
            await session.close()


async def main(args):

    started = time.monotonic()

    tasks = select_tasks(args)

    checkpoint = args.checkpoint or f"base:{MODEL}"

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    traces_path = output / "episodes.jsonl"

    if traces_path.exists():
        raise FileExistsError(
            f"Evaluation already exists: {traces_path}. "
            "Choose a new output directory."
        )

    print("=== DisputeBench Evaluation ===")
    print(f"Model: {MODEL}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Split: {args.split}")
    print(f"Episodes: {len(tasks)}")
    print(f"Concurrency: {args.concurrency}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    formatter = message_formatter(
        MODEL,
        tokenizer,
        enable_thinking=False,
    )

    runtime = AgentSession.Runtime(
        formatter=formatter,
        params=SamplingParams(
            max_tokens=MAX_TURN_TOKENS,
            temperature=EVAL_TEMPERATURE,
        ),
    )

    service = await ServiceClient.Config(
        project=os.environ["LOOPER_PROJECT"],
        display_name="disputebench-eval",
    ).build()

    results = []
    pending = []

    try:

        print("Creating sampler...", flush=True)

        sampler = await service.create_sampling_client(
            SamplerConfig(
                checkpoint_name=checkpoint,
                max_seq_len=MAX_SEQ_LEN,
                max_concurrent_sequences=args.concurrency,
            )
        )

        print("[PASS] Sampler created", flush=True)

        semaphore = asyncio.Semaphore(args.concurrency)

        pending = [
            asyncio.create_task(
                evaluate_one(
                    task,
                    runtime,
                    sampler,
                    semaphore,
                )
            )
            for task in tasks
        ]

        with traces_path.open("w") as handle:

            for future in asyncio.as_completed(pending):

                result = await future

                results.append(result)

                handle.write(
                    json.dumps(result, default=str) + "\n"
                )
                handle.flush()

                print(
                    f"[{len(results)}/{len(tasks)}] "
                    f"{result['expected_outcome']} | "
                    f"reward={result['reward']:.2f} | "
                    f"success="
                    f"{result['metrics'].get('task_success', 0):.0f} | "
                    f"stop={result['stop_reason']}",
                    flush=True,
                )

    finally:

        for future in pending:
            if not future.done():
                future.cancel()

        if pending:
            await asyncio.gather(
                *pending,
                return_exceptions=True,
            )

        try:
            await service.close()
        finally:

            summary = {
                "model": MODEL,
                "checkpoint": checkpoint,
                "split": args.split,
                "diagnostic": args.diagnostic,
                "evaluation_temperature": EVAL_TEMPERATURE,
                "max_turn_tokens": MAX_TURN_TOKENS,
                "max_seq_len": MAX_SEQ_LEN,
                "enable_thinking": False,
                "fingerprints": {
                    name: hashlib.sha256(
                        Path(name).read_bytes()
                    ).hexdigest()
                    for name in (
                        f"data/{args.split}.jsonl",
                        "dispute_agent/tasks.py",
                        "dispute_agent/config.py",
                        "dispute_agent/environment.py",
                        "dispute_agent/verifier.py",
                        "dispute_agent/policies.py",
                        "dispute_agent/dataset.py",
                        "dispute_agent/schemas.py",
                        "requirements.lock.txt",
                    )
                },
                "requested_episodes": len(tasks),
                "complete": len(results) == len(tasks),
                "elapsed_seconds": round(
                    time.monotonic() - started, 3
                ),
                **summarize(results),
            }

            (output / "summary.json").write_text(
                json.dumps(summary, indent=2)
            )

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nResults saved: {output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="validation",
    )

    parser.add_argument("--checkpoint", default=None)

    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--diagnostic",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("Concurrency must be positive")

    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")

    if args.diagnostic and args.split != "validation":
        parser.error("Diagnostics must use validation data")

    asyncio.run(main(args))
