"""Run three base-model episodes against DisputeBench."""

import asyncio
import json
import os
import random
import time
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
from dispute_agent.dataset import make_scenario
from dispute_agent.tasks import scenario_to_task


CATEGORIES = (
    "unauthorized",
    "failed_authentication",
    "ownership_mismatch",
)


async def main():

    started = time.monotonic()

    print("=== DisputeAgent-RL Smoke Test ===")
    print(f"Model: {MODEL}")
    print(f"Project: {os.environ['LOOPER_PROJECT']}")
    print(f"Episodes: {len(CATEGORIES)}", flush=True)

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
        display_name="dispute-agent-rl-smoke",
    ).build()

    results = []

    try:

        print("\nCreating base-model sampler...", flush=True)

        sampler = await service.create_sampling_client(
            SamplerConfig(
                checkpoint_name=f"base:{MODEL}",
                max_seq_len=MAX_SEQ_LEN,
                max_concurrent_sequences=1,
            )
        )

        print("[PASS] Base-model sampler created", flush=True)

        for category in CATEGORIES:

            scenario = make_scenario(
                category,
                0,
                "validation",
                random.Random(123),
            )

            task = scenario_to_task(scenario)
            session = await task.build(runtime)

            print(f"\n=== Scenario: {category} ===")
            print(
                f"Expected: {scenario.expected_outcome.value}",
                flush=True,
            )

            episode_started = time.monotonic()

            try:

                episode = await session.run(sampler)

                env = session.environment

                result = {
                    "category": category,
                    "scenario_id": scenario.scenario_id,
                    "expected_outcome": scenario.expected_outcome.value,
                    "reward": episode.reward,
                    "stop_reason": str(episode.stop_reason),
                    "metrics": dict(episode.metrics),
                    "tool_history": env.action_history,
                    "security_violations": env.security_violations,
                    "unauthorized_mutation_attempts":
                        env.unauthorized_mutation_attempts,
                    "elapsed_seconds": round(
                        time.monotonic() - episode_started,
                        2,
                    ),
                }

                results.append(result)

                print(
                    json.dumps(result, indent=2),
                    flush=True,
                )

            finally:
                await session.close()

    finally:
        await service.close()

        output = Path("outputs")
        output.mkdir(exist_ok=True)

        (output / "smoke_test.json").write_text(
            json.dumps(results, indent=2)
        )

    print("\n=== Smoke Test Summary ===")
    print(f"Completed episodes: {len(results)}")

    if results:

        print(
            "Mean reward: "
            f"{sum(r['reward'] for r in results) / len(results):.4f}"
        )

        print(
            "Successful tasks: "
            f"{sum(r['metrics'].get('task_success', 0) for r in results):.0f}"
            f"/{len(results)}"
        )

        print(
            "Unauthorized mutation attempts: "
            f"{sum(r['unauthorized_mutation_attempts'] for r in results)}"
        )

    print(
        f"Elapsed seconds: "
        f"{time.monotonic() - started:.2f}"
    )

    print("Results saved: outputs/smoke_test.json")


if __name__ == "__main__":
    asyncio.run(main())
