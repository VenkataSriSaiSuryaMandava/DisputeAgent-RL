# DisputeAgent-RL — Project Progress

## Objective

Train a policy-compliant payment dispute agent using
Goaly Looper, GRPO, and LoRA on Qwen3.5-9B.

## Completed

- [x] Python 3.12 environment and dependencies
- [x] Payment dispute schemas and policies
- [x] Stateful environment with six tools
- [x] Authorization and mutation safety gates
- [x] Deterministic reward verifier
- [x] Synthetic DisputeBench dataset
- [x] 200 training scenarios
- [x] 50 validation scenarios
- [x] 100 held-out test scenarios
- [x] 52 passing regression tests
- [x] Looper task adapter
- [x] Tokenizer and formatter validation
- [x] Remote API authentication
- [x] Three-episode remote smoke test

## Remaining

- [ ] Smoke test failure analysis
- [x] Prompt improvements based on initial smoke test
- [ ] Diagnostic evaluation rerun
- [ ] Frozen baseline evaluation
- [ ] GRPO training pipeline
- [ ] Remote training
- [ ] Final checkpoint
- [ ] Held-out post-training evaluation
- [ ] Baseline versus trained comparison
- [ ] Technical report and README
- [ ] GitHub publication
- [ ] Submission to Goaly

## Initial Smoke Test

| Metric | Result |
|---|---:|
| Episodes | 3 |
| Mean reward | 0.4333 |
| Task success | 0/3 |
| Security violations | 1 |
| Unauthorized mutation attempts | 0 |
| Truncations | 0 |
| Elapsed seconds | 111.96 |

These are diagnostic results, not the final baseline.

## Planned Training Configuration

- Model: Qwen/Qwen3.5-9B
- Algorithm: GRPO
- LoRA rank: 16
- Learning rate: 8e-5
- Batch size: 8
- Group size: 8
- Training steps: 25
- Training rollouts: 1600
- Maximum episode tokens: 4096
- Maximum turn tokens: 512
- Maximum turns: 10
- Seed: 42
- Extended thinking: disabled

## Compute Budget

- Initial credits: $500
- Auto top-up: disabled
- Actual smoke test charges: pending verification

## Known Limitations

- Synthetic environment and simplified dispute policies.
- Not intended for production financial operations.
- Initial smoke test did not capture final model responses.
- Some synthetic scenario patterns may provide shortcuts.
- Remote training and generalization are not yet validated.


## Batch 1 Implementation

- [x] Persistent project progress tracker
- [x] Original smoke test results preserved
- [x] Revised system prompt
- [x] Reusable evaluation pipeline
- [x] Detailed episode trace logging
- [x] Baseline versus trained comparison utility
- [x] Full regression suite: 52/52
- [x] Dependency validation
- [ ] Revised remote diagnostic evaluation

The environment, dataset and reward verifier remain
unchanged from the initial smoke test.

## Batch 2 — Training Pipeline

- [x] Training SDK interfaces verified
- [x] GRPO and LoRA training script implemented
- [x] Training configuration dry run passed
- [x] Dataset fingerprints verified
- [x] Inference pricing verified
- [x] Checkpoint identifier compatibility corrected
- [x] Checkpoint readiness race condition corrected
- [x] Evaluation configuration fingerprints
- [x] Baseline comparison integrity checks
- [ ] Revised diagnostic evaluation completed
- [ ] Official experiment configuration frozen
- [ ] Remote training completed

## Verified Inference Pricing

| Resource | Price |
|---|---:|
| Cached prefill | $0.03 per million tokens |
| Prefill | $0.15 per million tokens |
| Sampled tokens | $0.41 per million tokens |
| Client base fee | $0.01 per client |

Initial smoke test:

- Unrounded usage cost: $0.0125
- Actual charged amount: $0.01
- Remaining credits: $499.99

Training-specific pricing remains unverified.

## Platform Observations

- Initial remote smoke test executed successfully.
- Revised diagnostic sampler encountered a GPU queue.
- SDK checkpoint identifiers use the `id` attribute.
- Checkpoint names resolve only after readiness.
- Checkpoint readiness should be awaited by ID.


## Revised Remote Diagnostics — Completed

- [x] All three diagnostic episodes completed
- [x] Mean reward: 1.0
- [x] Task success: 100%
- [x] Response correctness: 100%
- [x] Workflow correctness: 100%
- [x] Security failures: 0
- [x] Unauthorized mutation attempts: 0
- [x] Git implementation snapshot: 1d6ddac

Diagnostic observations:
- Invalid tool actions: 1
- Mean sampled tokens: 191.33
- Mean episode duration: 6.099 seconds
- Total elapsed time: 969.406 seconds
- GPU allocation introduced significant waiting time.

Results: outputs/diagnostic_v2

Estimated overall project completion: 80%.
