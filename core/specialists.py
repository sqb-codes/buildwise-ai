"""
BuildWise AI - Specialist Agents

Each specialist is a BuildWiseAgent with one tool, its own system prompt and
a JSON output contract. A run is isolated: every task gets a new agent with
empty history, and the reply is parsed and citation-checked into a
SpecialistReport. Specialist runs never raise for API or report failures;
they return a "failed" report that requires human review.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from core.buildwise_agent import BuildWiseAgent, RunResult
from core.report_validation import ReportVerification, validate_specialist_output
from core.tool_executor import DEFAULT_REGISTRY, ToolRegistry
from core.untrusted_content import encode_untrusted
from prompt_loader import PROMPTS_DIR, load_prompt
from schemas.specialist_report import SpecialistReport

if TYPE_CHECKING:
    # Imported for typing only: claude_client imports config.
    from core.claude_client import ClaudeClient

logger = logging.getLogger(__name__)

EMPTY_TASK_MESSAGE = "The specialist task is empty."


@dataclass(frozen=True)
class AgentSpec:
    """
    Everything needed to build one specialist agent.

    model None uses the ClaudeClient default (CLAUDE_MODEL).
    """

    name: str
    prompt_file: str
    registry: ToolRegistry
    model: str | None = None
    max_tool_rounds: int = 3

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("AgentSpec name must not be empty.")
        if self.max_tool_rounds < 1:
            raise ValueError("AgentSpec max_tool_rounds must be at least 1.")

    @property
    def prompt_path(self) -> Path:
        return PROMPTS_DIR / self.prompt_file


@dataclass(frozen=True)
class SpecialistResult:
    """
    A specialist's checked report, plus the agent run behind it for audit.

    run is None when no agent run finished (empty task or API error).
    """

    name: str
    verification: ReportVerification
    run: RunResult | None = None

    @property
    def report(self) -> SpecialistReport:
        return self.verification.report


class SpecialistAgent:
    def __init__(self, spec: AgentSpec, claude_client: "ClaudeClient"):
        self.spec = spec
        self.claude_client = claude_client
        # Loaded once so a missing or empty prompt fails at construction.
        self.system_prompt = load_prompt(spec.prompt_path)

    def run(self, task: str) -> SpecialistResult:
        """Run one isolated task and return a validated report."""

        if not task or not task.strip():
            return self._failed(EMPTY_TASK_MESSAGE)

        # A new agent per task, so no history is shared between tasks.
        agent = BuildWiseAgent(
            self.claude_client,
            system_prompt=self.system_prompt,
            model=self.spec.model,
            max_tool_rounds=self.spec.max_tool_rounds,
            tools=self.spec.registry.tools,
            tool_executor=self.spec.registry.execute,
        )

        try:
            run = agent.run(f"<task>\n{encode_untrusted(task)}\n</task>")
        except RuntimeError as ex:
            # ClaudeClient raises user-safe messages; details are already logged.
            logger.warning("Specialist %s run failed: %s", self.spec.name, ex)
            return self._failed(str(ex))

        if not run.succeeded:
            # answer holds the agent's user-safe fallback message.
            logger.warning("Specialist %s stopped: %s", self.spec.name, run.status)
            return self._failed(run.answer, run)

        return SpecialistResult(
            name=self.spec.name,
            verification=validate_specialist_output(run.answer, run.tool_calls),
            run=run,
        )

    def _failed(
        self, error: str, run: RunResult | None = None
    ) -> SpecialistResult:
        return SpecialistResult(
            name=self.spec.name,
            verification=ReportVerification(
                report=SpecialistReport(status="failed", human_review_required=True),
                error=error,
            ),
            run=run,
        )


EQUIPMENT_SPECIALIST = AgentSpec(
    name="equipment_specialist",
    prompt_file="specialists/equipment_specialist.txt",
    registry=DEFAULT_REGISTRY.subset(["equipment_lookup"]),
)

TECHNICAL_QUERY_SPECIALIST = AgentSpec(
    name="technical_query_specialist",
    prompt_file="specialists/technical_query_specialist.txt",
    registry=DEFAULT_REGISTRY.subset(["technical_query_lookup"]),
)

DOCUMENT_SPECIALIST = AgentSpec(
    name="document_specialist",
    prompt_file="specialists/document_specialist.txt",
    registry=DEFAULT_REGISTRY.subset(["document_search"]),
    # Searches may need a refined second query before the forced answer round.
    max_tool_rounds=4,
)

SPECIALIST_SPECS = {
    spec.name: spec
    for spec in (EQUIPMENT_SPECIALIST, TECHNICAL_QUERY_SPECIALIST, DOCUMENT_SPECIALIST)
}
