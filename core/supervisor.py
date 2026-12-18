"""
BuildWise AI - Engineering Supervisor

A BuildWiseAgent whose only tools delegate to the specialist agents. Claude
decides which specialists to call; several delegations in one response run
one after another, and later rounds can delegate follow-up tasks. Each
specialist's validated report goes back to the supervisor as a tool result.

Every Messages API call in one user request, from the supervisor or a
specialist, counts against a shared call budget.
"""

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from core.buildwise_agent import BuildWiseAgent, RunResult
from core.specialists import (
    SPECIALIST_SPECS,
    AgentSpec,
    SpecialistAgent,
    SpecialistResult,
)
from core.tool_executor import ToolRegistry
from prompt_loader import PROMPTS_DIR, load_prompt
from schemas.specialist_report import DelegationResult
from tools.delegation_tools import (
    DELEGATION_SPECIALISTS,
    DELEGATION_TOOLS,
    MAX_DELEGATION_TASK_LENGTH,
)

if TYPE_CHECKING:
    # Imported for typing only: claude_client imports config.
    from core.claude_client import ClaudeClient

logger = logging.getLogger(__name__)

SUPERVISOR_PROMPT_PATH = PROMPTS_DIR / "supervisor_prompt.txt"

BUDGET_EXHAUSTED_MESSAGE = (
    "The API call budget for this question is used up. "
    "Answer with the evidence already gathered."
)

# A specialist needs one call for a tool and one for its report.
MIN_SPECIALIST_CALLS = 2

# Calls kept back from specialists so the supervisor can always answer.
SUPERVISOR_RESERVE = 1


@dataclass
class CallBudget:
    """Messages API calls allowed for one user request."""

    limit: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def reset(self):
        self.used = 0


class BudgetedClaudeClient:
    """
    Wraps a ClaudeClient and charges every create_message() call to a budget.

    reserve calls are kept back for other callers. The last call this client
    may make is sent with tool_choice none, so it returns text instead of
    starting a tool round it cannot finish.
    """

    def __init__(
        self, claude_client: "ClaudeClient", budget: CallBudget, reserve: int = 0
    ):
        self.claude_client = claude_client
        self.budget = budget
        self.reserve = reserve

    def available(self) -> int:
        return self.budget.remaining - self.reserve

    def create_message(self, **request):
        available = self.available()

        if available <= 0:
            raise RuntimeError(BUDGET_EXHAUSTED_MESSAGE)

        if available == 1 and request.get("tools"):
            request["tool_choice"] = {"type": "none"}

        self.budget.used += 1
        return self.claude_client.create_message(**request)


@dataclass(frozen=True)
class SupervisorRunResult:
    """
    Outcome of one supervisor request.

    answer adds a human-review notice to run.answer when any specialist
    report requires review.
    """

    run: RunResult
    answer: str
    specialist_results: list[SpecialistResult] = field(default_factory=list)
    api_calls: int = 0
    human_review_required: bool = False


class SupervisorAgent:
    def __init__(
        self,
        claude_client: "ClaudeClient",
        system_prompt: str | None = None,
        model: str | None = None,
        max_tool_rounds: int = 5,
        max_history_turns: int = 10,
        max_api_calls: int = 15,
        specialist_specs: dict[str, AgentSpec] | None = None,
    ):
        if max_api_calls < 1:
            raise ValueError("max_api_calls must be at least 1.")

        specs = specialist_specs if specialist_specs is not None else SPECIALIST_SPECS

        self.budget = CallBudget(max_api_calls)
        specialist_client = BudgetedClaudeClient(
            claude_client, self.budget, reserve=SUPERVISOR_RESERVE
        )
        self._specialist_client = specialist_client

        # Results from the current request, in delegation order.
        self._results: list[SpecialistResult] = []

        handlers = {
            tool_name: self._make_handler(
                SpecialistAgent(specs[spec_name], specialist_client)
            )
            for tool_name, spec_name in DELEGATION_SPECIALISTS.items()
        }
        self.registry = ToolRegistry(DELEGATION_TOOLS, handlers)

        self.agent = BuildWiseAgent(
            BudgetedClaudeClient(claude_client, self.budget),
            system_prompt=system_prompt
            if system_prompt is not None
            else load_prompt(SUPERVISOR_PROMPT_PATH),
            model=model,
            max_tool_rounds=max_tool_rounds,
            max_history_turns=max_history_turns,
            tools=self.registry.tools,
            tool_executor=self.registry.execute,
        )

    def _make_handler(self, specialist: SpecialistAgent):
        name = specialist.spec.name

        def delegate(task: str) -> dict:
            if len(task) > MAX_DELEGATION_TASK_LENGTH:
                return DelegationResult(
                    status="invalid_input",
                    specialist=name,
                    message=f"The task must be at most {MAX_DELEGATION_TASK_LENGTH} characters.",
                ).model_dump()

            if self._specialist_client.available() < MIN_SPECIALIST_CALLS:
                logger.warning("Delegation to %s skipped: call budget used up", name)
                return DelegationResult(
                    status="error", specialist=name, message=BUDGET_EXHAUSTED_MESSAGE
                ).model_dump()

            result = specialist.run(task)
            self._results.append(result)
            return to_delegation_result(result).model_dump()

        return delegate

    def run(self, user_message: str) -> SupervisorRunResult:
        """
        Answer one user request. Raises RuntimeError on a supervisor API
        failure, leaving history unchanged, like BuildWiseAgent.
        """

        self.budget.reset()
        self._results = []

        run = self.agent.run(user_message)

        results = list(self._results)
        review = any(result.report.human_review_required for result in results)

        answer = run.answer
        if run.succeeded and review:
            flagged = ", ".join(
                dict.fromkeys(
                    result.name
                    for result in results
                    if result.report.human_review_required
                )
            )
            answer += f"\n\nHuman review required: flagged by {flagged}."

        return SupervisorRunResult(
            run=run,
            answer=answer,
            specialist_results=results,
            api_calls=self.budget.used,
            human_review_required=review,
        )

    def chat(self, user_message: str) -> str:
        return self.run(user_message).answer

    def clear_history(self):
        self.agent.clear_history()

    def get_history(self) -> list[dict]:
        return self.agent.get_history()


def to_delegation_result(result: SpecialistResult) -> DelegationResult:
    """Turn a specialist's checked report into the supervisor's tool result."""

    report = result.report
    removed = len(result.verification.unsupported_facts)

    if report.status == "failed":
        status = "error"
        message = (
            f"{result.name} could not complete the task: "
            f"{result.verification.error or 'no reason given.'} "
            "Report this as a gap. Do not infer values."
        )
    elif report.status == "no_evidence":
        status = "not_found"
        message = (
            f"{result.name} found no supporting evidence. "
            "Report this as a gap. Do not infer values."
        )
    else:
        status = "found"
        message = f"Validated report from {result.name}. Cite facts only with their given citations."

    if removed:
        message += f" {removed} unsupported fact(s) were removed and need human review."

    return DelegationResult(
        status=status,
        specialist=result.name,
        message=message,
        report=report,
        unsupported_fact_count=removed,
    )
