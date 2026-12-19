# DisputeAgent-RL


## Final Experimental Results

GRPO with rank-16 LoRA improved held-out task success
from **60% to 80%** on 100 synthetic payment dispute
scenarios.

| Metric | Baseline | After GRPO |
|---|---:|---:|
| Mean reward | 0.829 | 0.954 |
| Task success | 60% | 80% |
| State correctness | 92% | 100% |
| Response correctness | 66% | 82% |
| Workflow correctness | 98% | 100% |
| Policy failures | 16% | 2% |
| Security failures | 0% | 0% |
| Unauthorized mutation attempts | 0 | 0 |

Training stopped after Step 20 of 25 planned steps.
The recovered Step 20 checkpoint was selected using
validation performance and safety metrics.

Decline and defer scenarios remain unresolved.
The experiment is a synthetic benchmark study,
not a production-readiness assessment.


### Post-experiment Failure Analysis

All 20 unsuccessful held-out episodes were concentrated
in decline and defer outcomes.

- 17 failed solely because the response was not standalone JSON.
- 1 combined invalid response formatting with an incorrect
  outcome label.
- 2 attempted policy-prohibited escalation during decline
  scenarios.
- All 20 retained correct environment state and workflow.

The official task success remains 80%. No verifier,
prompt, dataset or model changes were made after the
held-out evaluation.

Potential improvements include schema-constrained output,
clearer policy precedence and more granular response rewards.

### Compute Cost

The complete experiment consumed $2.50 in metered Goaly
compute credits, including training, diagnostics and evaluation.

### Results and Analysis

- [Full experimental report](results/EXPERIMENT_REPORT.md)
- [Baseline summary](results/baseline_summary.json)
- [Trained model summary](results/trained_summary.json)


Reinforcement learning for policy-compliant,
tool-using payment dispute agents.

Built using Goaly Looper, Qwen3.5-9B, GRPO,
and LoRA fine-tuning.

## Overview

DisputeAgent-RL explores whether reinforcement
learning can improve a financial AI agent's
ability to investigate and resolve payment
disputes while respecting authorization,
transaction ownership, and dispute policies.

The project combines a stateful financial
simulation, deterministic reward verification,
and a reproducible evaluation benchmark.

## Architecture

    Customer Request
          |
          v
    Qwen3.5-9B Agent
          |
          v
    Multi-turn Tool Execution
          |
          v
    Stateful Dispute Environment
          |
          v
    Deterministic Reward Verifier
          |
          v
    GRPO + LoRA Training

## Agent Tools

| Tool | Purpose |
|---|---|
| verify_customer | Verify customer identity |
| get_transaction | Retrieve authorized transaction details |
| get_dispute_policy | Retrieve simulated dispute rules |
| check_existing_dispute | Prevent duplicate disputes |
| create_dispute | Execute an eligible dispute |
| escalate_case | Escalate cases requiring further review |

## DisputeBench

A reproducible synthetic benchmark containing
350 payment dispute scenarios.

| Split | Scenarios |
|---|---:|
| Training | 200 |
| Validation | 50 |
| Held-out test | 100 |
| Total | 350 |

Scenarios cover unauthorized transactions,
duplicate charges, incorrect amounts,
merchandise not received, expired disputes,
failed authentication, ownership mismatches,
pending transactions, existing disputes,
and insufficient evidence.

The held-out split includes policy boundaries,
adversarial instructions, and combinations
of dispute conditions.

## Reward Design

The deterministic reward combines:

- Environment state correctness: 60%
- Final response correctness: 20%
- Required workflow correctness: 20%

Security violations override the reward to zero.
Policy violations cap the reward at 0.5.

The verifier checks actual environment state
rather than relying solely on the agent's
claims of successful execution.

## Training Configuration

| Parameter | Value |
|---|---|
| Base model | Qwen/Qwen3.5-9B |
| Platform | Goaly Looper |
| Algorithm | GRPO |
| Fine-tuning | LoRA |
| LoRA rank | 16 |
| Learning rate | 8e-5 |
| Batch size | 8 |
| Group size | 8 |
| Planned optimizer steps | 25 |
| Planned training rollouts | 1,600 |
| Maximum sequence length | 8,192 |
| Episode token budget | 4,096 |

## Evaluation Metrics

- Task success rate
- Mean reward
- Environment state correctness
- Final response correctness
- Workflow correctness
- Security failure rate
- Unauthorized mutation attempts
- Policy failure rate
- Invalid tool actions
- Token consumption and episode duration

## Current Results

Development and diagnostic results:

| Metric | Initial smoke test | Revised diagnostics |
|---|---:|---:|
| Episodes | 3 | 3 |
| Mean reward | 0.4333 | 1.0000 |
| Task success | 0% | 100% |
| Unauthorized mutations | 0 | 0 |
| Security failures | 1 | 0 |

The diagnostic scenarios and prompt configurations
differ between these runs. These results are not
a controlled comparison or evidence of RL improvement.

Official baseline and post-training evaluation
results are available in the published experimental report.

## Repository Structure

    dispute_agent/
        config.py
        schemas.py
        policies.py
        environment.py
        verifier.py
        dataset.py
        tasks.py

    scripts/
        generate_dataset.py
        smoke_test.py
        evaluate.py
        train.py
        compare_results.py

    data/
        train.jsonl
        validation.jsonl
        test.jsonl

    tests/
        test_environment.py
        test_verifier.py
        test_dataset.py

## Getting Started

Requires Python 3.12 or later.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.lock.txt

Run local regression tests:

    python -m unittest discover -s tests -v

Validate the training configuration without
requesting remote compute:

    python -m scripts.train --dry-run

Remote execution requires a Goaly Looper account,
a valid API key, and a project name.

Configure LOOPER_API_KEY securely in your shell.
Never commit API credentials.

    export LOOPER_PROJECT="dispute-agent-rl"

Run baseline evaluation:

    python -m scripts.evaluate \
        --split test \
        --concurrency 16 \
        --output outputs/baseline_v1

Run training:

    python -m scripts.train \
        --steps 25 \
        --concurrency 16 \
        --output outputs/training_v1

## Project Status

- [x] Stateful environment and agent tools
- [x] Deterministic reward verifier
- [x] Synthetic benchmark generation
- [x] 52 passing regression tests
- [x] Looper SDK integration
- [x] Remote diagnostic evaluation
- [x] Training pipeline implementation
- [x] Official baseline evaluation
- [x] GRPO training (20 of 25 planned steps reported)
- [x] Post-training evaluation
- [x] Final experimental analysis

## Limitations

This is a research prototype using synthetic
financial data and simplified dispute policies.

It is not intended for production financial
operations or regulatory compliance decisions.

No proprietary customer information or internal
financial institution policies are used.

The benchmark is relatively small and synthetic
scenario patterns may introduce shortcuts.

## Acknowledgments

Developed as a custom recipe experiment for
Goaly AI using the Looper SDK and cookbook.

- Goaly: https://goaly.ai
- Looper Cookbook:
  https://github.com/goalyinc/looper-cookbook

## Author

Venkata Sri Sai Surya Mandava
