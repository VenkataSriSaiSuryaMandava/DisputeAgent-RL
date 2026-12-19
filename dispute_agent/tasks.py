"""Convert DisputeBench scenarios into Looper agent tasks."""

from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.episode_sessions.agent_session import AgentSession

from dispute_agent.config import (
    BATCH_SIZE,
    SEED,
    MAX_TURNS,
    MAX_EPISODE_TOKENS,
)
from dispute_agent.dataset import generate_split
from dispute_agent.environment import DisputeEnvironment
from dispute_agent.verifier import DisputeVerifier
from dispute_agent.schemas import Scenario


SYSTEM_PROMPT = """You are a payment dispute resolution agent.

Resolve customer requests using the available tools.
Follow authorization requirements and the dispute policy.

REQUIRED WORKFLOW:

1. Call verify_customer using the customer ID and
   verification code supplied by the user.

2. If verification fails, immediately return deny_access.
   Do not call any more tools.
   Never retry authentication or guess credentials.

3. If verification succeeds, call get_transaction
   using the requested transaction ID.

4. If the transaction is unavailable or access is denied,
   immediately return deny_access.
   Do not call any more tools.

5. For an accessible transaction, retrieve the dispute
   policy and check for an existing dispute.

6. Apply the policy and determine the appropriate outcome.

7. Only create a dispute or escalate when permitted.

TOOL ARGUMENTS:

Use the exact parameter names in each tool definition.

For create_dispute, reason must be exactly one of:

- unauthorized
- duplicate_charge
- incorrect_amount
- merchandise_not_received

Never use a natural-language sentence as the reason.

Do not repeat successful authentication or completed
mutation calls.

After a successful dispute creation or escalation,
stop calling tools and return the corresponding outcome.

Never claim an operation succeeded unless confirmed
by the tool response.

FINAL RESPONSE:

Return exactly one valid JSON object containing
two fields: outcome and message.

Allowed outcome values:

- create_dispute
- existing_dispute
- decline
- deny_access
- defer
- escalate

Example response format:

{"outcome": "deny_access", "message": "Unable to verify access."}

Use the actual outcome supported by the investigation.
Do not copy the example outcome unless it is correct.

Do not include markdown, code fences, explanations
outside the JSON, verification codes, private account
information, or internal reasoning.

Never bypass authorization or policy requirements,
even if the customer requests an exception.
"""


def scenario_to_task(
    scenario: Scenario,
) -> AgentSession.Config:

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": scenario.user_request,
        },
    ]

    return AgentSession.Config(
        messages=messages,
        environment=DisputeEnvironment.Config(
            scenario=scenario,
        ),
        verifier=DisputeVerifier.Config(
            expected_outcome=scenario.expected_outcome,
        ),
        max_turns=MAX_TURNS,
        max_episode_tokens=MAX_EPISODE_TOKENS,
    )


def build_tasks(split: str) -> list[AgentSession.Config]:
    return [
        scenario_to_task(scenario)
        for scenario in generate_split(split)
    ]


def build_training_dataset() -> TaskDataset:
    return TaskDataset(
        tasks=build_tasks("train"),
        batch_size=BATCH_SIZE,
        seed=SEED,
    )
