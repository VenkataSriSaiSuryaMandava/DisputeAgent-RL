"""Train DisputeAgent-RL using Looper GRPO and LoRA."""

import argparse
import asyncio
import hashlib
import json
import os
import time

from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

from looper_sdk import (
    AdamW,
    Lora,
    SamplingParams,
    ServiceClient,
    TrainingConfig,
)

from looper_cookbook import train_rl
from looper_cookbook.message_formatters.models import (
    message_formatter,
)

from dispute_agent.config import (
    MODEL,
    MAX_SEQ_LEN,
    MAX_TURN_TOKENS,
    MAX_EPISODE_TOKENS,
    EVAL_TEMPERATURE,
)

from dispute_agent.tasks import (
    build_tasks,
    build_training_dataset,
)


RANK = 16
LEARNING_RATE = 8e-5
BATCH_SIZE = 8
GROUP_SIZE = 8
TRAIN_STEPS = 25
TRAIN_TEMPERATURE = 1.0


def fingerprint(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def write_json(path, payload):
    Path(path).write_text(
        json.dumps(payload, indent=2, default=str)
    )


def experiment_config(args):

    return {
        "model": MODEL,
        "algorithm": "GRPO",
        "lora_rank": RANK,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "group_size": GROUP_SIZE,
        "steps": args.steps,
        "planned_rollouts":
            args.steps * BATCH_SIZE * GROUP_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "max_episode_tokens": MAX_EPISODE_TOKENS,
        "max_turn_tokens": MAX_TURN_TOKENS,
        "training_temperature": TRAIN_TEMPERATURE,
        "evaluation_temperature": EVAL_TEMPERATURE,
        "eval_every": args.eval_every,
        "save_every": args.save_every,
        "concurrency": args.concurrency,
        "enable_thinking": False,
        "fingerprints": {
            name: fingerprint(name)
            for name in (
                "data/train.jsonl",
                "data/validation.jsonl",
                "data/test.jsonl",
                "dispute_agent/config.py",
                "dispute_agent/tasks.py",
                "dispute_agent/environment.py",
                "dispute_agent/verifier.py",
                "dispute_agent/policies.py",
                "dispute_agent/dataset.py",
                "dispute_agent/schemas.py",
                "requirements.lock.txt",
            )
        },
    }


async def main(args):

    dataset = build_training_dataset()
    validation = build_tasks("validation")

    assert len(dataset.tasks) == 200
    assert len(validation) == 50
    assert dataset.batch_size == BATCH_SIZE

    metadata = experiment_config(args)

    training_config = TrainingConfig(
        model=MODEL,
        kind=Lora(rank=RANK),
        tokens_per_step=(
            BATCH_SIZE
            * GROUP_SIZE
            * MAX_EPISODE_TOKENS
        ),
        max_seq_len=MAX_SEQ_LEN,
        optimizer=AdamW(
            learning_rate=LEARNING_RATE,
        ),
    )

    rl_config = train_rl.Config(
        params=SamplingParams(
            max_tokens=MAX_TURN_TOKENS,
            temperature=TRAIN_TEMPERATURE,
            top_p=1.0,
        ),
        group_size=GROUP_SIZE,
        loss=train_rl.Grpo(),
        eval_params=SamplingParams(
            max_tokens=MAX_TURN_TOKENS,
            temperature=EVAL_TEMPERATURE,
        ),
        eval_every=args.eval_every,
        save_every=args.save_every,
    )

    print("=== DisputeAgent-RL Training ===")
    print(json.dumps(metadata, indent=2))

    if args.dry_run:
        print("[PASS] Training dataset validated")
        print("[PASS] TrainingConfig constructed")
        print("[PASS] GRPO configuration constructed")
        print("[PASS] Experiment fingerprints generated")
        print("[PASS] No remote compute requested")
        return

    if not os.environ.get("LOOPER_API_KEY"):
        raise RuntimeError("LOOPER_API_KEY is missing")

    if not os.environ.get("LOOPER_PROJECT"):
        raise RuntimeError("LOOPER_PROJECT is missing")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    run_name = (
        "dispute-grpo-"
        + datetime.now(timezone.utc).strftime(
            "%Y%m%d-%H%M%S"
        )
    )

    metadata["run_name"] = run_name

    write_json(
        output / "config.json",
        metadata,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    formatter = message_formatter(
        MODEL,
        tokenizer,
        enable_thinking=False,
    )

    started = time.monotonic()
    reports = []

    status = {
        "run_name": run_name,
        "status": "starting",
        "last_reported_step": 0,
    }

    write_json(output / "status.json", status)

    def on_step(report):

        row = {
            "step": report.step,
            "metrics": dict(report.metrics),
            "result": str(report.result),
            "version": str(report.version),
            "checkpoint": str(report.checkpoint),
            "elapsed_seconds": round(
                time.monotonic() - started, 2
            ),
        }

        reports.append(row)

        with (output / "steps.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

        status["last_reported_step"] = report.step
        write_json(output / "status.json", status)

        metrics = row["metrics"]

        print(
            f"\nStep {report.step}/{args.steps}"
            f" | reward={metrics.get('reward', 0):.4f}"
            f" | success={metrics.get('task_success', 0):.1%}"
            f" | groups_trained="
            f"{metrics.get('groups_trained', 0)}",
            flush=True,
        )

        print(
            json.dumps(metrics, indent=2),
            flush=True,
        )

    service = None

    try:

        service = await ServiceClient.Config(
            project=os.environ["LOOPER_PROJECT"],
            display_name=run_name,
        ).build()

        print("Creating training client...", flush=True)

        trainer = await service.create_training_client(
            training_config
        )

        status["run_id"] = str(trainer.run_id)
        status["status"] = "training_client_created"

        write_json(output / "status.json", status)

        await trainer.wait_until_ready()

        print("[PASS] Training client ready", flush=True)

        print("Creating training sampler...", flush=True)

        sampler = await trainer.create_sampling_client(
            max_seq_len=MAX_SEQ_LEN,
            max_concurrent_sequences=args.concurrency,
        )

        print("[PASS] Training sampler ready", flush=True)

        status["status"] = "training"
        write_json(output / "status.json", status)

        await train_rl.train(
            trainer,
            sampler,
            dataset,
            rl_config,
            formatter=formatter,
            steps=args.steps,
            eval_tasks=validation,
            on_step=on_step,
        )

        status["status"] = "saving_checkpoints"
        write_json(output / "status.json", status)

        state_name = run_name + "-state"
        weights_name = run_name + "-weights"

        print("Saving training state...", flush=True)

        state = await (
            await trainer.save_state(state_name)
        ).result()

        status["state_checkpoint_name"] = state_name
        status["state_checkpoint"] = str(state)
        write_json(output / "status.json", status)

        print("Exporting LoRA weights...", flush=True)

        weights = await (
            await trainer.save_weights(weights_name)
        ).result()

        status["weights_checkpoint_name"] = weights_name
        status["weights_checkpoint"] = str(weights)
        write_json(output / "status.json", status)

        for name, checkpoint in (
            (state_name, state),
            (weights_name, weights),
        ):

            status[name + "_id"] = checkpoint.id
            write_json(output / "status.json", status)

            ready = await service.wait_checkpoint(
                checkpoint.id,
                timeout_s=900,
            )

            print(
                f"[PASS] Checkpoint ready: {name}",
                flush=True,
            )

            status[name] = str(ready)
            write_json(output / "status.json", status)

        status["status"] = "completed"

        print("\n=== Training Complete ===")
        print(f"Final checkpoint: {weights_name}")

    except BaseException as exc:

        status["status"] = "failed_or_interrupted"
        status["error_type"] = type(exc).__name__

        raise

    finally:

        status["elapsed_seconds"] = round(
            time.monotonic() - started, 2
        )

        write_json(output / "status.json", status)
        write_json(output / "reports.json", reports)

        if service is not None:
            await service.close()

        print(f"Training artifacts: {output}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=TRAIN_STEPS,
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--save-every",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--output",
        default="outputs/training_v1",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    if not 1 <= args.steps <= TRAIN_STEPS:
        parser.error("Steps must be between 1 and 25")

    if min(
        args.eval_every,
        args.save_every,
        args.concurrency,
    ) < 1:
        parser.error("Intervals and concurrency must be positive")

    asyncio.run(main(args))
