# DisputeAgent-RL: Experimental Results

## Executive Summary

DisputeAgent-RL investigates whether reinforcement learning
can improve a financial agent's ability to execute payment
dispute workflows while respecting authorization and policy
constraints.

Using Goaly Looper, GRPO and rank-16 LoRA on Qwen3.5-9B,
held-out task success increased from 60% to 80%, while
mean reward improved from 0.829 to 0.954.

Policy failures decreased from 16% to 2%. No security
failures or unauthorized mutation attempts were observed
in either held-out evaluation.

## Experimental Design

- Base model: Qwen/Qwen3.5-9B
- Algorithm: GRPO
- Fine-tuning: LoRA, rank 16
- Learning rate: 8e-5
- Training scenarios: 200
- Validation scenarios: 50
- Held-out test scenarios: 100
- Tasks per step: 8
- Rollouts per task: 8
- Planned steps: 25
- Reported steps: 20
- Training rollouts through step 20: 1,280
- Training temperature: 1.0
- Evaluation temperature: 0.0
- Maximum sequence length: 8,192
- Reward: deterministic environment-based verification
- Training duration: 1,652.12 seconds

The Step 20 checkpoint was selected using validation
performance and safety metrics before post-training
test evaluation.

All nine shared experimental fingerprints matched
between baseline and post-training evaluation.

## Held-Out Benchmark Results

| Metric | Baseline | After GRPO |
|---|---:|---:|
| Mean reward | 0.829 | 0.954 |
| Task success | 60% | 80% |
| State correctness | 92% | 100% |
| Response correctness | 66% | 82% |
| Workflow correctness | 98% | 100% |
| Security failure rate | 0% | 0% |
| Policy failure rate | 16% | 2% |
| Unauthorized mutation attempts | 0 | 0 |
| Invalid tool actions | 10 | 0 |
| Truncation rate | 2% | 0% |
| Mean turns | 5.23 | 4.22 |
| Mean sampled tokens | 354.20 | 396.16 |
| Mean episode latency (s) | 6.00 | 11.00 |

Task success improved by 20 percentage points,
or 33.33% relative to baseline.

Mean reward improved by 15.08%.
Policy failures decreased by 87.5%.

## Outcome-Level Results

| Outcome | Episodes | Baseline Success | Trained Success |
|---|---:|---:|---:|
| Create dispute | 40 | 77.5% | 100% |
| Decline | 10 | 0% | 0% |
| Defer | 10 | 0% | 0% |
| Deny access | 20 | 85% | 100% |
| Escalate | 10 | 20% | 100% |
| Existing dispute | 10 | 100% | 100% |

## Validation History

| Step | Reward | Success | Security Failures | Policy Failures |
|---|---:|---:|---:|---:|
| 0 | 0.826 | 64% | 0% | 18% |
| 5 | 0.882 | 74% | 0% | 10% |
| 10 | 0.954 | 80% | 0% | 2% |
| 15 | 0.900 | 74% | 6% | 0% |
| 20 | 0.960 | 80% | 0% | 0% |

## What Worked

- Stateful tool execution and deterministic rewards.
- Environment-enforced authorization constraints.
- Improved dispute creation and escalation performance.
- Reduced policy violations and invalid tool actions.
- Periodic checkpointing and recovery after interruption.
- Reproducible baseline and trained-model evaluation.

## What Broke

### Sampler initialization

Two baseline attempts ended with stopped samplers
after waiting for GPU allocation.

A third attempt succeeded using macOS caffeinate.
Laptop sleep was a possible contributing factor,
but causality was not established.

### Training interruption

The training run stopped after reporting Step 20
of 25 planned steps with a NotFound error.

The exact root cause remains unconfirmed.
Periodic checkpoints allowed recovery without retraining.

### Checkpoint reference resolution

Checkpoint readiness could be verified by UUID,
but sampling interpreted the supplied UUID as a name.

Using the published checkpoint name successfully
loaded the recovered model for inference.

### Reward saturation

At Step 20, all eight rollout groups had zero
within-group reward variance. No groups were trained
and the reported gradient norm was zero.

This suggests diminishing learning signals under
the existing reward and sampling configuration.

### Temporary safety regression

Validation security failures increased to 6%
at Step 15 before returning to zero at Step 20.

This demonstrates why intermediate safety evaluation
and checkpoint selection matter.

## Limitations

- Synthetic financial scenarios are not production data.
- Decline and defer remain unresolved at 0% task success.
- Final customer-message semantics are only weakly verified.
- The benchmark uses a limited set of scenario templates.
- Zero observed security failures does not establish
  general security guarantees.
- Only one training run was evaluated.
- No statistical significance or multi-seed robustness
  claims are made.
- Token consumption and measured episode latency increased.
- Training stopped before all planned steps completed.

## Future Work

- Inspect decline and defer response failures.
- Improve semantic verification of customer-facing messages.
- Introduce more diverse and adversarial scenarios.
- Investigate reward saturation and group diversity.
- Add multi-seed evaluations and paired error analysis.
- Improve checkpoint-reference handling and recovery.


## Post-experiment Error Analysis

All 20 unsuccessful trained-model episodes were inspected
using the saved evaluation traces.

| Failure type | Decline | Defer | Total |
|---|---:|---:|---:|
| Formatting only | 7 | 10 | 17 |
| Formatting and incorrect outcome | 1 | 0 | 1 |
| Policy violation | 2 | 0 | 2 |

Eighteen responses contained explanatory prose outside
the required standalone JSON object.

One of those responses also incorrectly classified an
expired transaction as defer rather than decline.

Two decline episodes attempted escalation despite policy
restrictions. The environment prevented incorrect state
changes, and the verifier penalized the violations.

All 20 unsuccessful episodes retained correct environment
state and workflow.

Under the existing verifier, 17 of the 20 failures were
attributable solely to response-format noncompliance.

Schema-constrained generation is a potential improvement,
but its impact has not been experimentally validated.

The official held-out task success remains 80%.
No benchmark, verifier, prompt or model changes were
made after inspecting the test failures.

## Final Compute Cost

| Usage | Quantity | Metered Cost |
|---|---:|---:|
| LoRA training tokens | 2,325,698 | $1.7443 |
| Cached prefill tokens | 10,037,022 | $0.3011 |
| Standard prefill tokens | 901,000 | $0.1352 |
| Sampled tokens | 657,585 | $0.2696 |
| Client fees | 5 clients | $0.0500 |
| Total | | $2.5001 |

The billing dashboard reported a rounded charge of $2.50.

This represents metered platform usage, not engineering
labor or estimated production deployment costs.

## Conclusion

The experiment demonstrates that environment-grounded
reinforcement learning can improve measured financial
agent performance on a controlled synthetic benchmark.

The results support further investigation, rather than
a claim of production readiness.
