"""CrewAI orchestration service for executing approved action chains."""

from dataclasses import dataclass, field
import logging
import os
from typing import Any, Callable, Optional

from app.config import Settings
from app.database.repository import AssistantRepository
from app.models.schemas import ActionStatus, ActionType, PendingTaskState, PlannedAction
from app.services.auth_service import sanitize_credentials

logger = logging.getLogger(__name__)


class CrewExecutionError(Exception):
    """Raised when CrewAI fails to execute an approved action chain."""


@dataclass
class CrewExecutionOutcome:
    """Result returned after executing an approved action chain via CrewAI."""

    summary: str
    results_by_action_type: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed_by_tool: dict[str, str] = field(default_factory=dict)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    used_crewai_agent: bool = False


class CrewExecutionService:
    """Executes approved multi-step workflows using CrewAI Agent/Task/Crew and BaseTools."""

    def __init__(
        self,
        settings: Settings,
        crew_runner: Optional[
            Callable[[PendingTaskState, dict[str, Any]], str]
        ] = None,
        allow_tool_fallback: bool = False,
    ) -> None:
        self.settings = settings
        self.crew_runner = crew_runner
        self.allow_tool_fallback = allow_tool_fallback

    def execute_approved_task(
        self,
        repository: AssistantRepository,
        user_id: str,
        task_state: PendingTaskState,
        simulate_failure_tool: Optional[str] = None,
    ) -> CrewExecutionOutcome:
        """Execute pending/failed actions in an approved PendingTaskState with CrewAI tools."""
        os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("OTEL_SDK_DISABLED", "true")
        from app.tools.assistant_tools import ToolAuditLog, build_user_scoped_tools

        audit_log = ToolAuditLog()
        fail_on_tools = {simulate_failure_tool} if simulate_failure_tool else set()
        tools_map = build_user_scoped_tools(
            repository=repository,
            user_id=user_id,
            task_id=task_state.task_id,
            audit_log=audit_log,
            fail_on_tools=fail_on_tools,
        )

        ordered_actions = [
            a
            for a in sorted(task_state.actions, key=lambda a: a.order)
            if a.status != ActionStatus.SIMULATED_EXECUTED
        ]
        if not ordered_actions:
            return CrewExecutionOutcome(summary="All actions are already completed.")

        if self.crew_runner is not None:
            summary = self.crew_runner(task_state, tools_map)
            return CrewExecutionOutcome(
                summary=summary,
                results_by_action_type=self._map_results(audit_log.events),
                failed_by_tool=self._map_failures(audit_log.events),
                tool_events=list(audit_log.events),
                used_crewai_agent=False,
            )

        if self._has_live_gemini_key() and not self.allow_tool_fallback and not fail_on_tools:
            summary = self._run_crewai_agent(
                task_state=task_state,
                ordered_actions=ordered_actions,
                tools_map=tools_map,
            )
            results_map = self._map_results(audit_log.events)
            failed_map = self._map_failures(audit_log.events)

            missing_actions = [
                act
                for act in ordered_actions
                if self._expected_tool_for_action(act.action_type)
                and self._expected_tool_for_action(act.action_type) not in results_map
                and self._expected_tool_for_action(act.action_type) not in failed_map
            ]
            if missing_actions and not failed_map:
                logger.info(
                    "Running deterministic CrewAI tool completion for %d remaining step(s)",
                    len(missing_actions),
                )
                _, extra_failures = self._run_tools_directly(
                    task_state=task_state,
                    actions=missing_actions,
                    tools_map=tools_map,
                )
                results_map = self._map_results(audit_log.events)
                failed_map = {**failed_map, **extra_failures}

            return CrewExecutionOutcome(
                summary=summary,
                results_by_action_type=results_map,
                failed_by_tool=failed_map,
                tool_events=list(audit_log.events),
                used_crewai_agent=True,
            )

        # Sequential BaseTool execution (used for test stubs or repeatable failure simulation)
        summary, failed_map = self._run_tools_directly(
            task_state=task_state,
            actions=ordered_actions,
            tools_map=tools_map,
        )
        return CrewExecutionOutcome(
            summary=summary,
            results_by_action_type=self._map_results(audit_log.events),
            failed_by_tool={**self._map_failures(audit_log.events), **failed_map},
            tool_events=list(audit_log.events),
            used_crewai_agent=False,
        )

    def _has_live_gemini_key(self) -> bool:
        key = (self.settings.GEMINI_API_KEY or "").strip()
        return bool(key) and key != "test-key"

    @staticmethod
    def _is_transient_model_error(exc: Exception) -> bool:
        msg = str(exc).upper()
        return any(
            token in msg
            for token in (
                "503",
                "UNAVAILABLE",
                "429",
                "RESOURCE_EXHAUSTED",
                "504",
                "DEADLINE_EXCEEDED",
                "404",
                "NOT_FOUND",
            )
        )

    def _run_crewai_agent(
        self,
        task_state: PendingTaskState,
        ordered_actions: list[PlannedAction],
        tools_map: dict[str, Any],
    ) -> str:
        """Instantiate and kick off a CrewAI Agent + Task + Crew with user-scoped tools."""
        os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
        os.environ.setdefault("OTEL_SDK_DISABLED", "true")
        from crewai import Agent, Crew, LLM, Task

        fallbacks = list(getattr(self.settings, "GEMINI_FALLBACK_MODELS", []) or [])
        candidates = list(dict.fromkeys([self.settings.GEMINI_MODEL, *fallbacks]))

        entities = task_state.entities
        steps_text = "\n".join(
            f"{act.order}. [{act.action_type.value}] {act.description}"
            for act in ordered_actions
        )
        card_json = (
            task_state.extracted_card.model_dump_json()
            if task_state.extracted_card is not None
            else "None"
        )
        task_description = (
            "The user has EXPLICITLY APPROVED executing the following ordered actions:\n"
            f"{steps_text}\n\n"
            f"Validated entities (JSON):\n{entities.model_dump_json(indent=2)}\n\n"
            f"Extracted business card (if any):\n{card_json}\n\n"
            "TOOL EXECUTION RULES:\n"
            "- If scheduling or updating a meeting, call `create_or_update_meeting`.\n"
            "- If saving a contact, call `save_contact`.\n"
            "- If drafting an email, call `draft_email` (drafts are NEVER sent).\n"
            "- If creating a reminder, call `create_reminder` with `minutes_before` and `meeting_time`.\n"
            "- If searching a contact, call `search_contact`.\n"
            "Return a concise 1-2 sentence confirmation summarizing the tool results."
        )

        last_exc: Optional[Exception] = None
        for idx, model_name in enumerate(candidates):
            try:
                llm = LLM(
                    model=f"gemini/{model_name}",
                    api_key=self.settings.GEMINI_API_KEY,
                    temperature=0.0,
                )
                tool_list = list(tools_map.values())
                executor_agent = Agent(
                    role="Personal Assistant Action Executor",
                    goal=(
                        "Execute the user's explicitly approved sequence of actions accurately "
                        "using the provided tools and report only verified tool results."
                    ),
                    backstory=(
                        "You are a reliable, security-conscious personal assistant tool executor. "
                        "You always call tools in logical order, never send emails (only save drafts), "
                        "and never invent tool outputs."
                    ),
                    tools=tool_list,
                    llm=llm,
                    verbose=False,
                    allow_delegation=False,
                    max_iter=10,
                )
                crew_task = Task(
                    description=task_description,
                    expected_output=(
                        "A concise factual summary of all executed tools and their saved results."
                    ),
                    agent=executor_agent,
                )
                crew = Crew(
                    agents=[executor_agent],
                    tasks=[crew_task],
                    verbose=False,
                    tracing=False,
                )
                crew_result = crew.kickoff()
                raw_output = getattr(crew_result, "raw", None) or str(crew_result)
                return raw_output.strip() or "Approved actions executed via CrewAI."
            except Exception as exc:
                last_exc = exc
                if idx < len(candidates) - 1 and self._is_transient_model_error(exc):
                    logger.warning(
                        "CrewAI model '%s' transiently unavailable (%s); trying '%s'.",
                        model_name,
                        exc,
                        candidates[idx + 1],
                    )
                    continue
                logger.exception("CrewAI execution failed: %s", sanitize_credentials(str(exc)))
                raise CrewExecutionError(
                    f"CrewAI tool execution failed: {sanitize_credentials(str(exc))}"
                ) from exc

        raise CrewExecutionError(
            f"CrewAI tool execution failed: {sanitize_credentials(str(last_exc))}"
        )

    def _run_tools_directly(
        self,
        task_state: PendingTaskState,
        actions: list[PlannedAction],
        tools_map: dict[str, Any],
    ) -> tuple[str, dict[str, str]]:
        """Invoke the CrewAI BaseTool instances sequentially, halting cleanly on failure."""
        entities = task_state.entities
        summaries: list[str] = []
        failures: dict[str, str] = {}

        for action in actions:
            tool_name = self._expected_tool_for_action(action.action_type)
            try:
                if action.action_type == ActionType.SEARCH_CONTACT:
                    raw = tools_map["search_contact"]._run(
                        query=entities.contact_name or ""
                    )
                    summaries.append(f"search_contact={raw}")

                elif action.action_type == ActionType.SAVE_CONTACT:
                    card = task_state.extracted_card
                    name = (card.name if card else None) or entities.contact_name or "Unknown Contact"
                    email = (card.email if card else None) or entities.contact_email or ""
                    department = (
                        (card.company if card else None)
                        or entities.contact_company
                        or "External"
                    )
                    phone = (card.phone if card else None) or entities.contact_phone or ""
                    raw = tools_map["save_contact"]._run(
                        name=name,
                        email=email,
                        department=department,
                        phone=phone,
                    )
                    summaries.append(f"save_contact={raw}")

                elif action.action_type in {
                    ActionType.SCHEDULE_MEETING,
                    ActionType.UPDATE_MEETING,
                }:
                    if entities.meeting_date and entities.meeting_time:
                        participants = list(entities.participants)
                        if not participants and entities.contact_name:
                            participants = [entities.contact_name]
                        title = entities.meeting_title or (
                            f"Meeting with {', '.join(participants)}"
                            if participants
                            else "Scheduled Meeting"
                        )
                        raw = tools_map["create_or_update_meeting"]._run(
                            title=title,
                            meeting_date=entities.meeting_date,
                            meeting_time=entities.meeting_time,
                            duration_minutes=entities.meeting_duration_minutes or 30,
                            participants=participants,
                            is_internal=entities.is_internal_meeting,
                        )
                        summaries.append(f"create_or_update_meeting={raw}")

                elif action.action_type == ActionType.DRAFT_EMAIL:
                    recipient_name = (
                        entities.contact_name
                        or (entities.participants[0] if entities.participants else None)
                        or "Recipient"
                    )
                    topic = (
                        entities.email_requirements
                        or entities.meeting_title
                        or (
                            f"meeting on {entities.meeting_date} at {entities.meeting_time}"
                            if entities.meeting_date and entities.meeting_time
                            else "follow-up"
                        )
                    )
                    subject = f"Follow-up: {topic}"[:240]
                    body = (
                        f"Hi {recipient_name},\n\n"
                        f"Writing to follow up regarding {topic}.\n\n"
                        "Best regards,"
                    )
                    raw = tools_map["draft_email"]._run(
                        recipient_name=recipient_name,
                        recipient_email=entities.contact_email,
                        subject=subject,
                        body=body,
                    )
                    summaries.append(f"draft_email={raw}")

                elif action.action_type == ActionType.CREATE_REMINDER:
                    raw = tools_map["create_reminder"]._run(
                        description=action.description,
                        remind_at_date=entities.meeting_date,
                        minutes_before=entities.reminder_minutes_before,
                        meeting_time=entities.meeting_time,
                    )
                    summaries.append(f"create_reminder={raw}")
            except Exception as exc:
                err_msg = sanitize_credentials(str(exc))
                if tool_name:
                    failures[tool_name] = err_msg
                logger.warning(
                    "Tool step order=%d (%s) failed: %s",
                    action.order,
                    tool_name or action.action_type.value,
                    err_msg,
                )
                break

        summary_text = "; ".join(summaries) if summaries else "No actions succeeded."
        return summary_text, failures

    @staticmethod
    def _expected_tool_for_action(action_type: ActionType) -> Optional[str]:
        mapping = {
            ActionType.SEARCH_CONTACT: "search_contact",
            ActionType.SAVE_CONTACT: "save_contact",
            ActionType.SCHEDULE_MEETING: "create_or_update_meeting",
            ActionType.UPDATE_MEETING: "create_or_update_meeting",
            ActionType.DRAFT_EMAIL: "draft_email",
            ActionType.CREATE_REMINDER: "create_reminder",
        }
        return mapping.get(action_type)

    @staticmethod
    def _map_results(
        execution_log: list[dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        mapped: dict[str, dict[str, Any]] = {}
        for event in execution_log:
            if not event.get("success", True):
                continue
            tool_name = event.get("tool")
            result = event.get("result")
            if isinstance(tool_name, str) and isinstance(result, dict):
                mapped[tool_name] = result
        return mapped

    @staticmethod
    def _map_failures(
        execution_log: list[dict[str, Any]]
    ) -> dict[str, str]:
        failed: dict[str, str] = {}
        for event in execution_log:
            if event.get("success", True):
                continue
            tool_name = event.get("tool")
            error = event.get("error") or "Tool execution failed."
            if isinstance(tool_name, str):
                failed[tool_name] = str(error)
        return failed
