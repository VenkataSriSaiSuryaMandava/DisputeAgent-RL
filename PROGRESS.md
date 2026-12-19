# DisputeAgent-RL — Project Progress


## Current Status — Final Experiment

The technical experiment and public deliverables are complete.

- [x] Environment and benchmark implementation
- [x] 52 passing regression tests
- [x] Diagnostic evaluation
- [x] Frozen baseline evaluation
- [x] GRPO training: 20 of 25 planned steps reported
- [x] Validation-based checkpoint selection
- [x] Checkpoint recovery and inference
- [x] Held-out post-training evaluation
- [x] Automated results comparison
- [x] Experimental report and GitHub publication
- [x] Final failure classification
- [x] Repository credential audit
- [x] Final compute cost verification
- [ ] Submission email to Goaly
- [ ] Platform feedback email

Final held-out task success: 80% (baseline: 60%).

Final mean reward: 0.954 (baseline: 0.829).

Total metered compute cost: $2.50.

Training was interrupted after Step 20. The recovered
checkpoint was evaluated without additional training.

The entries below are historical development records.
Earlier unchecked tasks, cost estimates and completion
percentages are superseded by this final status.

---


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

## Official Baseline — Attempt 1

- Model: Qwen/Qwen3.5-9B
- Evaluation split: test
- Planned episodes: 100
- Concurrency: 16
- Status: Failed during remote sampler initialization
- Completed episodes: 0
- Error: SamplerFailed / CreationError
- Sampler ID: 0bebb06d-f3fe-4772-a75c-62279ca0fd17
- Observed behavior: GPU queue followed by stopped state
- Root cause: Not confirmed
- Recovery: Retry with concurrency 8
- Benchmark and reward configuration remain unchanged.


## Official Baseline — Completed

- [x] Baseline attempt 3 completed successfully
- [x] All 100 held-out test episodes evaluated
- [x] Model: Qwen/Qwen3.5-9B
- [x] Evaluation temperature: 0.0
- [x] Concurrency: 8
- [x] Sleep prevention: macOS caffeinate
- [x] Mean reward: 0.829
- [x] Task success rate: 60%
- [x] State correctness: 92%
- [x] Response correctness: 66%
- [x] Workflow correctness: 98%
- [x] Security failure rate: 0%
- [x] Policy failure rate: 16%
- [x] Unauthorized mutation attempts: 0

### Outcome-level baseline

| Outcome | Episodes | Mean Reward | Success |
|---|---:|---:|---:|
| Create dispute | 40 | 0.875 | 77.5% |
| Decline | 10 | 0.660 | 0% |
| Defer | 10 | 0.650 | 0% |
| Deny access | 20 | 0.970 | 85% |
| Escalate | 10 | 0.540 | 20% |
| Existing dispute | 10 | 1.000 | 100% |

### Additional observations

- Invalid tool actions: 10
- Truncation rate: 2%
- Mean sampled tokens: 354.2
- Mean episode duration: 5.99963 seconds
- Total elapsed time: 782.798 seconds
- Results: outputs/baseline_v3
- Two earlier sampler initialization attempts failed.
- Third attempt succeeded with laptop sleep prevention.
- Causal relationship between laptop sleep and sampler
  termination remains unconfirmed.

### Experimental integrity

The held-out test dataset, prompt, environment, reward
function and evaluation settings remain frozen.

Next milestone: GRPO training with 25 optimization steps
and 1,600 training rollouts.


## Final Experimental Milestone

- [x] Baseline evaluation: 100 episodes
- [x] GRPO training: 20 of 25 planned steps reported
- [x] Periodic checkpoint recovery
- [x] Validation-based checkpoint selection
- [x] Post-training evaluation: 100 episodes
- [x] Task success: 60% to 80%
- [x] Mean reward: 0.829 to 0.954
- [x] Policy failures: 16% to 2%
- [x] Zero observed held-out security failures
- [x] Zero observed unauthorized mutation attempts
- [x] Final experimental report generated

Training interruption and remaining model limitations
are documented in results/EXPERIMENT_REPORT.md.
