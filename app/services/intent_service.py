"""Intent resolution, entity merging, memory preferences, card validation, and simulation."""

from dataclasses import dataclass, field
from datetime import datetime
import logging
from typing import Optional
import uuid

from app.database.repository import AssistantRepository
from app.models.schemas import (
    ActionStatus,
    ActionType,
    ExtractedBusinessCard,
    ExtractedEntities,
    LLMStructuredResponse,
    PendingTaskState,
    PlannedAction,
    TaskStatus,
)
from app.services.card_service import CardService
from app.services.crew_service import CrewExecutionError, CrewExecutionService
from app.services.memory_service import MemoryService
from app.utils.date_parser import normalize_time, parse_reminder_minutes, resolve_date

logger = logging.getLogger(__name__)


FIELD_LABELS = {
    "contact_name": "contact name",
    "participants": "participant(s)",
    "meeting_date": "meeting date",
    "meeting_time": "meeting time",
    "reminder_offset": "reminder time (e.g., 1 hour before)",
    "email_requirements": "email details or topic",
}


@dataclass
class IntentProcessingResult:
    """Output produced by IntentService for a single user turn."""

    assistant_message: str
    is_follow_up: bool
    task_status: Optional[TaskStatus]
    actions: list[PlannedAction]
    entities: ExtractedEntities
    missing_information: list[str]
    clarification_questions: list[str]
    ambiguous_contacts: dict[str, list[dict[str, str]]]
    execution_note: str
    pending_task_to_save: Optional[PendingTaskState]
    extracted_card: Optional[ExtractedBusinessCard] = None
    uncertain_card_fields: list[str] = field(default_factory=list)
    duplicate_contacts: list[dict[str, str]] = field(default_factory=list)
    applied_preferences: dict[str, str] = field(default_factory=dict)
    preference_conflicts: list[str] = field(default_factory=list)


class IntentService:
    """Validates LLM output, applies persistent memory & card checks, and plans actions."""

    def __init__(
        self,
        repository: AssistantRepository,
        memory_service: Optional[MemoryService] = None,
        card_service: Optional[CardService] = None,
        crew_service: Optional[CrewExecutionService] = None,
    ) -> None:
        self.repository = repository
        self.memory_service = memory_service or MemoryService(repository)
        self.card_service = card_service or CardService(repository)
        self.crew_service = crew_service

    def process(
        self,
        llm_output: LLMStructuredResponse,
        existing_task: Optional[PendingTaskState],
        user_id: str,
        timezone_name: str,
        reference_dt: datetime,
        raw_message: str = "",
        extracted_card: Optional[ExtractedBusinessCard] = None,
        simulate_failure_tool: Optional[str] = None,
    ) -> IntentProcessingResult:
        """Process structured LLM intent against task state, persistent memory, and contacts."""
        if llm_output.operation_mode == "cancel_existing":
            return self._handle_cancel(existing_task, llm_output.is_follow_up)

        if llm_output.operation_mode == "interruption_query":
            return self._handle_interruption(
                llm_output=llm_output,
                existing_task=existing_task,
                user_id=user_id,
            )

        if llm_output.operation_mode == "confirm_existing" and existing_task is not None:
            return self._handle_confirm(
                existing_task=existing_task,
                user_id=user_id,
                timezone_name=timezone_name,
                reference_dt=reference_dt,
                simulate_failure_tool=simulate_failure_tool,
            )

        # Handle persistent memory preference updates/removals immediately (Feature 3)
        pref_applied, pref_conflicts, pref_notes = ({}, [], [])
        if llm_output.preference_operations:
            pref_applied, pref_conflicts, pref_notes = self.memory_service.apply_operations(
                user_id=user_id,
                operations=llm_output.preference_operations,
            )

        is_update = (
            llm_output.operation_mode == "update_existing" and existing_task is not None
        )

        # Merge/validate business card if uploaded now or carried from existing task (Feature 4)
        active_card = extracted_card or (
            existing_task.extracted_card if is_update else None
        )
        uncertain_card_fields: list[str] = []
        duplicate_contacts: list[dict[str, str]] = []

        entities = self._merge_entities(
            existing_entities=existing_task.entities if is_update else None,
            llm_output=llm_output,
            timezone_name=timezone_name,
            reference_dt=reference_dt,
        )

        if active_card is not None:
            if is_update and extracted_card is None:
                active_card = self._patch_card_from_entities(active_card, entities)
            active_card, uncertain_card_fields, duplicate_contacts = (
                self.card_service.validate_and_check_duplicates(
                    user_id=user_id,
                    card=active_card,
                )
            )
            entities = self._apply_card_to_entities(entities, active_card)

        raw_actions = self._merge_actions(
            existing_task=existing_task if is_update else None,
            llm_output=llm_output,
            entities=entities,
        )

        # Pure preference-only request (no meeting/email/contact task pending)
        action_types = {a.action_type for a in raw_actions}
        if raw_actions and action_types.issubset(
            {
                ActionType.SAVE_PREFERENCE,
                ActionType.REMOVE_PREFERENCE,
                ActionType.VIEW_PREFERENCES,
            }
        ):
            return self._handle_preference_only_turn(
                user_id=user_id,
                raw_actions=raw_actions,
                entities=entities,
                pref_applied=pref_applied,
                pref_conflicts=pref_conflicts,
                pref_notes=pref_notes,
                existing_task=existing_task,
            )

        if not raw_actions or (
            len(raw_actions) == 1 and raw_actions[0].action_type == ActionType.CLARIFY
        ):
            question = (
                llm_output.llm_clarification_question
                or "Could you clarify what action you would like me to help with?"
            )
            clarify_action = PlannedAction(
                order=1,
                action_type=ActionType.CLARIFY,
                status=ActionStatus.NEEDS_CLARIFICATION,
                description="Clarify user intent",
                entities=entities,
            )
            return IntentProcessingResult(
                assistant_message=question,
                is_follow_up=llm_output.is_follow_up,
                task_status=(
                    existing_task.status
                    if existing_task
                    else TaskStatus.AWAITING_CLARIFICATION
                ),
                actions=[clarify_action],
                entities=entities,
                missing_information=[],
                clarification_questions=[question],
                ambiguous_contacts={},
                execution_note="No action executed; waiting for clarification.",
                pending_task_to_save=existing_task,
                extracted_card=active_card,
                uncertain_card_fields=uncertain_card_fields,
                duplicate_contacts=duplicate_contacts,
                applied_preferences=pref_applied,
                preference_conflicts=pref_conflicts,
            )

        # Apply persistent scheduling preferences when scheduling/updating meetings (Feature 3)
        sched_applied_prefs: dict[str, str] = {}
        sched_pref_conflicts: list[str] = []
        if action_types.intersection(
            {ActionType.SCHEDULE_MEETING, ActionType.UPDATE_MEETING}
        ):
            entities, sched_applied_prefs, sched_pref_conflicts = (
                self.memory_service.apply_scheduling_preferences(
                    user_id=user_id,
                    entities=entities,
                    raw_message=raw_message,
                    llm_is_internal=llm_output.is_internal_meeting,
                )
            )
            for action in raw_actions:
                action.entities = entities.model_copy(deep=True)

        merged_applied_prefs = {**sched_applied_prefs, **pref_applied}
        merged_pref_conflicts = pref_conflicts + sched_pref_conflicts

        ambiguous_contacts, contact_matches_map = (
            self._check_contact_ambiguities(user_id=user_id, entities=entities)
            if active_card is None
            else ({}, {})
        )

        evaluated_actions, all_missing = self._evaluate_actions(
            actions=raw_actions,
            entities=entities,
            ambiguous_contacts=ambiguous_contacts,
            contact_matches_map=contact_matches_map,
            user_id=user_id,
            uncertain_card_fields=uncertain_card_fields,
            duplicate_contacts=duplicate_contacts,
            preference_conflicts=merged_pref_conflicts,
            preference_notes=pref_notes,
        )

        clarification_questions = self._build_clarification_questions(
            missing_fields=all_missing,
            ambiguous_contacts=ambiguous_contacts,
            uncertain_card_fields=uncertain_card_fields,
            duplicate_contacts=duplicate_contacts,
            preference_conflicts=merged_pref_conflicts,
            llm_question=llm_output.llm_clarification_question,
            llm_ambiguous_refs=llm_output.ambiguous_references,
        )

        task_status = self._determine_task_status(
            evaluated_actions=evaluated_actions,
            all_missing=all_missing,
            ambiguous_contacts=ambiguous_contacts,
            has_clarification=bool(clarification_questions),
        )

        task_id = existing_task.task_id if is_update else str(uuid.uuid4())
        pending_task = PendingTaskState(
            task_id=task_id,
            status=task_status,
            actions=evaluated_actions,
            entities=entities,
            missing_fields=all_missing,
            ambiguous_contacts=ambiguous_contacts,
            extracted_card=active_card,
            uncertain_card_fields=uncertain_card_fields,
            duplicate_contacts=duplicate_contacts,
        )

        assistant_message, execution_note = self._compose_response_text(
            evaluated_actions=evaluated_actions,
            entities=entities,
            clarification_questions=clarification_questions,
            task_status=task_status,
            contact_matches_map=contact_matches_map,
            applied_preferences=merged_applied_prefs,
            active_card=active_card,
        )

        return IntentProcessingResult(
            assistant_message=assistant_message,
            is_follow_up=is_update or llm_output.is_follow_up,
            task_status=task_status,
            actions=evaluated_actions,
            entities=entities,
            missing_information=all_missing,
            clarification_questions=clarification_questions,
            ambiguous_contacts=ambiguous_contacts,
            execution_note=execution_note,
            pending_task_to_save=pending_task,
            extracted_card=active_card,
            uncertain_card_fields=uncertain_card_fields,
            duplicate_contacts=duplicate_contacts,
            applied_preferences=merged_applied_prefs,
            preference_conflicts=merged_pref_conflicts,
        )

    def _handle_preference_only_turn(
        self,
        user_id: str,
        raw_actions: list[PlannedAction],
        entities: ExtractedEntities,
        pref_applied: dict[str, str],
        pref_conflicts: list[str],
        pref_notes: list[str],
        existing_task: Optional[PendingTaskState],
    ) -> IntentProcessingResult:
        """Handle standalone save/remove/view preference requests without disturbing pending tasks."""
        current_prefs = self.memory_service.get_preferences_map(user_id)
        actions: list[PlannedAction] = []
        for act in raw_actions:
            actions.append(
                act.model_copy(
                    update={
                        "status": ActionStatus.SIMULATED_EXECUTED,
                        "simulated_result": {
                            "preferences": current_prefs,
                            "updated": pref_applied,
                            "notes": pref_notes,
                            "conflicts": pref_conflicts,
                        },
                    }
                )
            )

        if any(a.action_type == ActionType.VIEW_PREFERENCES for a in actions):
            if current_prefs:
                formatted = "; ".join(f"{k}={v}" for k, v in current_prefs.items())
                msg = f"Your saved preferences: {formatted}."
            else:
                msg = "You do not have any saved preferences yet."
        else:
            parts = pref_notes + pref_conflicts
            msg = " ".join(parts) if parts else "Preferences updated."
            if existing_task is not None:
                msg += " Your active pending task is still preserved."

        return IntentProcessingResult(
            assistant_message=msg,
            is_follow_up=False,
            task_status=existing_task.status if existing_task else TaskStatus.SIMULATED_COMPLETED,
            actions=actions,
            entities=entities,
            missing_information=[],
            clarification_questions=[],
            ambiguous_contacts={},
            execution_note="Persistent user preferences updated in SQLite.",
            pending_task_to_save=existing_task,
            applied_preferences=pref_applied or current_prefs,
            preference_conflicts=pref_conflicts,
        )

    def _handle_cancel(
        self, existing_task: Optional[PendingTaskState], is_follow_up: bool
    ) -> IntentProcessingResult:
        if existing_task is None:
            return IntentProcessingResult(
                assistant_message="There is no active pending task to cancel.",
                is_follow_up=is_follow_up,
                task_status=None,
                actions=[],
                entities=ExtractedEntities(),
                missing_information=[],
                clarification_questions=[],
                ambiguous_contacts={},
                execution_note="No pending task existed.",
                pending_task_to_save=None,
            )

        cancelled_actions = [
            action.model_copy(update={"status": ActionStatus.CANCELLED})
            for action in existing_task.actions
        ]
        cancelled_task = existing_task.model_copy(
            update={"status": TaskStatus.CANCELLED, "actions": cancelled_actions}
        )
        return IntentProcessingResult(
            assistant_message="Okay, I have cancelled the pending task.",
            is_follow_up=True,
            task_status=TaskStatus.CANCELLED,
            actions=cancelled_actions,
            entities=existing_task.entities,
            missing_information=[],
            clarification_questions=[],
            ambiguous_contacts={},
            execution_note="Pending task was cancelled; no actions were executed.",
            pending_task_to_save=cancelled_task,
        )

    def _handle_interruption(
        self,
        llm_output: LLMStructuredResponse,
        existing_task: Optional[PendingTaskState],
        user_id: str,
    ) -> IntentProcessingResult:
        """Handle a side query (e.g. contact search) without overwriting the active pending task."""
        query_name = llm_output.merged_entities.contact_name
        if not query_name and llm_output.actions:
            query_name = llm_output.actions[0].entities.contact_name

        if not query_name:
            question = (
                llm_output.llm_clarification_question
                or "Who would you like me to look up?"
            )
            return IntentProcessingResult(
                assistant_message=question,
                is_follow_up=False,
                task_status=existing_task.status if existing_task else None,
                actions=[],
                entities=ExtractedEntities(),
                missing_information=["contact_name"],
                clarification_questions=[question],
                ambiguous_contacts={},
                execution_note="Side query needs clarification; existing pending task preserved.",
                pending_task_to_save=existing_task,
            )

        matches = self.repository.search_contacts(user_id=user_id, query=query_name)
        action = PlannedAction(
            order=1,
            action_type=ActionType.SEARCH_CONTACT,
            status=ActionStatus.SIMULATED_EXECUTED,
            description=f"Search contact for '{query_name}'",
            entities=ExtractedEntities(contact_name=query_name),
            simulated_result={"matches": matches, "count": len(matches)},
        )

        if not matches:
            msg = f"No contact found matching '{query_name}' in your directory."
        elif len(matches) == 1:
            c = matches[0]
            msg = f"Found contact: {c['name']} ({c['department']}) — {c['email']}, {c['phone']}."
        else:
            options = ", ".join(f"{c['name']} ({c['department']})" for c in matches)
            msg = f"Multiple contacts match '{query_name}': {options}."

        if existing_task is not None:
            msg += " Your previous pending task is still active whenever you're ready to continue."

        return IntentProcessingResult(
            assistant_message=msg,
            is_follow_up=False,
            task_status=existing_task.status if existing_task else None,
            actions=[action],
            entities=ExtractedEntities(contact_name=query_name),
            missing_information=[],
            clarification_questions=[],
            ambiguous_contacts={query_name: matches} if len(matches) > 1 else {},
            execution_note="Simulated read-only contact search executed; pending task preserved.",
            pending_task_to_save=existing_task,
        )

    def _handle_confirm(
        self,
        existing_task: PendingTaskState,
        user_id: str,
        timezone_name: str,
        reference_dt: datetime,
        simulate_failure_tool: Optional[str] = None,
    ) -> IntentProcessingResult:
        """Execute planned actions via CrewAI tools upon explicit user confirmation."""
        if existing_task.status == TaskStatus.SIMULATED_COMPLETED:
            return IntentProcessingResult(
                assistant_message=(
                    "This task has already been executed. "
                    "If you want to make changes, describe the update and I will prepare it for re-approval."
                ),
                is_follow_up=True,
                task_status=existing_task.status,
                actions=existing_task.actions,
                entities=existing_task.entities,
                missing_information=[],
                clarification_questions=[],
                ambiguous_contacts={},
                execution_note="No duplicate execution performed; task was already completed.",
                pending_task_to_save=existing_task,
                extracted_card=existing_task.extracted_card,
                duplicate_contacts=existing_task.duplicate_contacts,
            )

        ambiguous_contacts, contact_matches_map = (
            self._check_contact_ambiguities(
                user_id=user_id,
                entities=existing_task.entities,
            )
            if existing_task.extracted_card is None
            else ({}, {})
        )

        # Only block confirmation on missing required fields or unresolved ambiguities;
        # duplicate_contacts / preference_conflicts can be explicitly confirmed by the user.
        evaluated_actions, all_missing = self._evaluate_actions(
            actions=existing_task.actions,
            entities=existing_task.entities,
            ambiguous_contacts=ambiguous_contacts,
            contact_matches_map=contact_matches_map,
            user_id=user_id,
            uncertain_card_fields=existing_task.uncertain_card_fields,
            duplicate_contacts=[],
            preference_conflicts=[],
            preference_notes=[],
        )

        # On recovery/retry of a partial failure, preserve already-completed actions so they are not re-run.
        if existing_task.status == TaskStatus.PARTIAL_FAILURE:
            prev_by_order = {a.order: a for a in existing_task.actions}
            preserved_actions: list[PlannedAction] = []
            for act in evaluated_actions:
                prev = prev_by_order.get(act.order)
                if prev is not None and prev.status == ActionStatus.SIMULATED_EXECUTED:
                    preserved_actions.append(prev)
                else:
                    preserved_actions.append(act.model_copy(update={"error": None}))
            evaluated_actions = preserved_actions

        if all_missing or ambiguous_contacts or existing_task.uncertain_card_fields:
            questions = self._build_clarification_questions(
                missing_fields=all_missing,
                ambiguous_contacts=ambiguous_contacts,
                uncertain_card_fields=existing_task.uncertain_card_fields,
                duplicate_contacts=[],
                preference_conflicts=[],
                llm_question=None,
                llm_ambiguous_refs=[],
            )
            status = (
                TaskStatus.AWAITING_CLARIFICATION
                if (ambiguous_contacts or existing_task.uncertain_card_fields)
                and not all_missing
                else TaskStatus.AWAITING_INFO
            )
            updated_task = existing_task.model_copy(
                update={
                    "status": status,
                    "actions": evaluated_actions,
                    "missing_fields": all_missing,
                    "ambiguous_contacts": ambiguous_contacts,
                }
            )
            return IntentProcessingResult(
                assistant_message="I cannot confirm this yet. " + " ".join(questions),
                is_follow_up=True,
                task_status=status,
                actions=evaluated_actions,
                entities=existing_task.entities,
                missing_information=all_missing,
                clarification_questions=questions,
                ambiguous_contacts=ambiguous_contacts,
                execution_note="Blocked execution because required or uncertain fields need resolution.",
                pending_task_to_save=updated_task,
                extracted_card=existing_task.extracted_card,
                uncertain_card_fields=existing_task.uncertain_card_fields,
                duplicate_contacts=existing_task.duplicate_contacts,
            )

        task_for_execution = existing_task.model_copy(update={"actions": evaluated_actions})
        crew_results_by_tool: dict[str, dict] = {}
        failed_by_tool: dict[str, str] = {}
        used_crewai_agent = False
        crew_summary = ""
        if self.crew_service is not None:
            outcome = self.crew_service.execute_approved_task(
                repository=self.repository,
                user_id=user_id,
                task_state=task_for_execution,
                simulate_failure_tool=simulate_failure_tool,
            )
            crew_results_by_tool = outcome.results_by_action_type
            failed_by_tool = outcome.failed_by_tool
            used_crewai_agent = outcome.used_crewai_agent
            crew_summary = outcome.summary

        # Handle partial or full tool failure honestly without claiming success
        if failed_by_tool:
            partial_actions: list[PlannedAction] = []
            for action in evaluated_actions:
                if action.status == ActionStatus.SIMULATED_EXECUTED:
                    partial_actions.append(action)
                    continue
                expected_tool = CrewExecutionService._expected_tool_for_action(action.action_type)
                if expected_tool and expected_tool in crew_results_by_tool:
                    partial_actions.append(
                        action.model_copy(
                            update={
                                "status": ActionStatus.SIMULATED_EXECUTED,
                                "simulated_result": crew_results_by_tool[expected_tool],
                                "error": None,
                            }
                        )
                    )
                elif expected_tool and expected_tool in failed_by_tool:
                    err = failed_by_tool[expected_tool]
                    partial_actions.append(
                        action.model_copy(
                            update={
                                "status": ActionStatus.FAILED,
                                "error": err,
                                "simulated_result": {
                                    "failed": True,
                                    "tool": expected_tool,
                                    "error": err,
                                },
                            }
                        )
                    )
                else:
                    partial_actions.append(
                        action.model_copy(
                            update={
                                "status": ActionStatus.PLANNED,
                                "error": None,
                                "simulated_result": None,
                            }
                        )
                    )

            partial_task = existing_task.model_copy(
                update={
                    "status": TaskStatus.PARTIAL_FAILURE,
                    "actions": partial_actions,
                    "missing_fields": [],
                    "ambiguous_contacts": {},
                    "uncertain_card_fields": [],
                }
            )
            succeeded_desc = [
                a.description for a in partial_actions if a.status == ActionStatus.SIMULATED_EXECUTED
            ]
            failed_desc = [
                f"{a.description} ({a.error})"
                for a in partial_actions
                if a.status == ActionStatus.FAILED
            ]
            pending_desc = [
                a.description for a in partial_actions if a.status == ActionStatus.PLANNED
            ]
            parts = []
            if succeeded_desc:
                parts.append(f"Completed: {', '.join(succeeded_desc)}.")
            if failed_desc:
                parts.append(f"Failed: {', '.join(failed_desc)}.")
            if pending_desc:
                parts.append(f"Not executed yet: {', '.join(pending_desc)}.")
            parts.append(
                "Please reply 'retry' or 'confirm' to resume the failed/pending actions without duplicating completed records."
            )
            return IntentProcessingResult(
                assistant_message="Partial execution failure. " + " ".join(parts),
                is_follow_up=True,
                task_status=TaskStatus.PARTIAL_FAILURE,
                actions=partial_actions,
                entities=existing_task.entities,
                missing_information=[],
                clarification_questions=[],
                ambiguous_contacts={},
                execution_note=(
                    "Partial failure recorded. Completed actions are preserved in SQLite; retry will resume only failed/pending steps."
                ),
                pending_task_to_save=partial_task,
                extracted_card=existing_task.extracted_card,
                duplicate_contacts=existing_task.duplicate_contacts,
            )

        simulated_actions: list[PlannedAction] = []
        for action in evaluated_actions:
            if action.status == ActionStatus.SIMULATED_EXECUTED and action.simulated_result is not None:
                simulated_actions.append(action)
                continue

            sim_result = action.simulated_result
            if action.action_type == ActionType.SAVE_CONTACT:
                if "save_contact" in crew_results_by_tool:
                    sim_result = crew_results_by_tool["save_contact"]
                elif existing_task.extracted_card:
                    saved = self.card_service.save_card_contact(
                        user_id=user_id, card=existing_task.extracted_card
                    )
                    sim_result = {
                        "saved_contact": saved,
                        "note": "Contact persisted to user's synthetic directory.",
                    }
            elif action.action_type in {
                ActionType.SCHEDULE_MEETING,
                ActionType.UPDATE_MEETING,
            }:
                if "create_or_update_meeting" in crew_results_by_tool:
                    sim_result = crew_results_by_tool["create_or_update_meeting"]
            elif action.action_type == ActionType.DRAFT_EMAIL:
                if "draft_email" in crew_results_by_tool:
                    sim_result = crew_results_by_tool["draft_email"]
            elif action.action_type == ActionType.CREATE_REMINDER:
                if "create_reminder" in crew_results_by_tool:
                    sim_result = crew_results_by_tool["create_reminder"]

            if sim_result is None:
                sim_result = {
                    "simulated": True,
                    "action_type": action.action_type.value,
                    "executed_at": reference_dt.isoformat(),
                    "timezone": timezone_name,
                    "entities": action.entities.model_dump(exclude_none=True),
                    "note": "Simulated execution only; no real external message was sent.",
                }

            simulated_actions.append(
                action.model_copy(
                    update={
                        "status": ActionStatus.SIMULATED_EXECUTED,
                        "simulated_result": sim_result,
                        "error": None,
                    }
                )
            )

        completed_task = existing_task.model_copy(
            update={
                "status": TaskStatus.SIMULATED_COMPLETED,
                "actions": simulated_actions,
                "missing_fields": [],
                "ambiguous_contacts": {},
                "uncertain_card_fields": [],
            }
        )
        summary = ", ".join(a.description for a in simulated_actions)
        executor_label = "CrewAI agent" if used_crewai_agent else "CrewAI tools"
        has_draft = any(a.action_type == ActionType.DRAFT_EMAIL for a in simulated_actions)
        draft_note = " Email draft saved with status='draft' (not sent)." if has_draft else ""
        msg = (
            f"Confirmed! Executed via {executor_label}: {summary}.{draft_note} "
            "(Note: All changes are stored in your isolated local workspace; no real external email/calendar invites were sent.)"
        )
        if crew_summary and used_crewai_agent:
            msg = f"Confirmed! {crew_summary}{draft_note}"

        return IntentProcessingResult(
            assistant_message=msg,
            is_follow_up=True,
            task_status=TaskStatus.SIMULATED_COMPLETED,
            actions=simulated_actions,
            entities=existing_task.entities,
            missing_information=[],
            clarification_questions=[],
            ambiguous_contacts={},
            execution_note=(
                f"Confirmed actions executed via {executor_label} and persisted to SQLite."
            ),
            pending_task_to_save=completed_task,
            extracted_card=existing_task.extracted_card,
            duplicate_contacts=existing_task.duplicate_contacts,
        )

    def _merge_entities(
        self,
        existing_entities: Optional[ExtractedEntities],
        llm_output: LLMStructuredResponse,
        timezone_name: str,
        reference_dt: datetime,
    ) -> ExtractedEntities:
        """Merge extracted entities with existing state and resolve dates/times deterministically."""
        base = (
            existing_entities.model_copy(deep=True)
            if existing_entities is not None
            else ExtractedEntities()
        )
        incoming = llm_output.merged_entities

        for action in llm_output.actions:
            for field_name in ExtractedEntities.model_fields:
                if getattr(incoming, field_name) in (None, []):
                    action_val = getattr(action.entities, field_name)
                    if action_val not in (None, []):
                        setattr(incoming, field_name, action_val)

        scalar_fields = [
            "contact_name",
            "contact_email",
            "contact_phone",
            "contact_company",
            "contact_title",
            "meeting_title",
            "meeting_date_raw",
            "meeting_time_raw",
            "meeting_duration_minutes",
            "is_internal_meeting",
            "reminder_time_raw",
            "reminder_minutes_before",
            "email_requirements",
        ]
        for field_name in scalar_fields:
            val = getattr(incoming, field_name)
            if val is not None:
                setattr(base, field_name, val)

        if incoming.meeting_date_raw is not None:
            base.meeting_date = resolve_date(
                incoming.meeting_date_raw,
                timezone_name=timezone_name,
                reference_dt=reference_dt,
            )
        elif incoming.meeting_date is not None:
            resolved = resolve_date(
                incoming.meeting_date,
                timezone_name=timezone_name,
                reference_dt=reference_dt,
            )
            base.meeting_date = resolved or incoming.meeting_date

        if incoming.meeting_time_raw is not None:
            base.meeting_time = normalize_time(incoming.meeting_time_raw)
        elif incoming.meeting_time is not None:
            base.meeting_time = normalize_time(incoming.meeting_time)

        if incoming.reminder_time_raw is not None:
            parsed_mins = parse_reminder_minutes(incoming.reminder_time_raw)
            if parsed_mins is not None:
                base.reminder_minutes_before = parsed_mins

        participants = list(base.participants)
        if existing_entities is None:
            for person in incoming.participants:
                self._append_unique_name(participants, person)
            if incoming.contact_name:
                self._append_unique_name(participants, incoming.contact_name)
        else:
            for person in llm_output.participants_to_add:
                self._append_unique_name(participants, person)
            for person in incoming.participants:
                self._append_unique_name(participants, person)
            if incoming.contact_name:
                replaced = False
                for idx, existing_name in enumerate(participants):
                    if (
                        existing_name.lower() in incoming.contact_name.lower()
                        and existing_name.lower() != incoming.contact_name.lower()
                    ):
                        participants[idx] = incoming.contact_name
                        replaced = True
                if not replaced:
                    self._append_unique_name(participants, incoming.contact_name)

        for person_to_remove in llm_output.participants_to_remove:
            participants = [
                p for p in participants if p.lower() != person_to_remove.lower()
            ]

        base.participants = participants
        if not base.contact_name and participants:
            base.contact_name = participants[0]
        elif incoming.contact_name:
            base.contact_name = incoming.contact_name

        return base

    @staticmethod
    def _patch_card_from_entities(
        card: ExtractedBusinessCard, entities: ExtractedEntities
    ) -> ExtractedBusinessCard:
        """Apply user corrections from follow-up turns onto a pending ExtractedBusinessCard."""
        updated = card.model_copy(deep=True)
        uncertain = list(updated.uncertain_fields)

        mapping = {
            "name": entities.contact_name,
            "email": entities.contact_email,
            "phone": entities.contact_phone,
            "company": entities.contact_company,
            "title": entities.contact_title,
        }
        for card_field, val in mapping.items():
            if val is not None and val != getattr(updated, card_field):
                setattr(updated, card_field, val)
                if card_field in uncertain:
                    uncertain.remove(card_field)

        updated.uncertain_fields = uncertain
        return updated

    @staticmethod
    def _apply_card_to_entities(
        entities: ExtractedEntities, card: ExtractedBusinessCard
    ) -> ExtractedEntities:
        """Populate entity fields from a validated business card."""
        updated = entities.model_copy(deep=True)
        if card.name:
            updated.contact_name = card.name
            if all(p.lower() != card.name.lower() for p in updated.participants):
                updated.participants = [card.name] + updated.participants
        if card.email:
            updated.contact_email = card.email
        if card.phone:
            updated.contact_phone = card.phone
        if card.company:
            updated.contact_company = card.company
        if card.title:
            updated.contact_title = card.title
        return updated

    @staticmethod
    def _append_unique_name(target: list[str], candidate: str) -> None:
        cleaned = candidate.strip()
        if not cleaned:
            return
        if all(existing.lower() != cleaned.lower() for existing in target):
            target.append(cleaned)

    def _merge_actions(
        self,
        existing_task: Optional[PendingTaskState],
        llm_output: LLMStructuredResponse,
        entities: ExtractedEntities,
    ) -> list[PlannedAction]:
        """Build ordered PlannedAction list, preserving and updating existing actions on follow-up."""
        if existing_task is None:
            sorted_llm_actions = sorted(llm_output.actions, key=lambda a: a.order)
            return [
                PlannedAction(
                    order=idx + 1,
                    action_type=act.action_type,
                    status=ActionStatus.IDENTIFIED,
                    description=act.description,
                    entities=entities.model_copy(deep=True),
                )
                for idx, act in enumerate(sorted_llm_actions)
            ]

        merged_actions = [a.model_copy(deep=True) for a in existing_task.actions]
        existing_types = {a.action_type for a in merged_actions}

        for incoming_act in sorted(llm_output.actions, key=lambda a: a.order):
            target_type = (
                ActionType.SCHEDULE_MEETING
                if incoming_act.action_type == ActionType.UPDATE_MEETING
                and ActionType.SCHEDULE_MEETING in existing_types
                else incoming_act.action_type
            )
            if target_type not in existing_types and target_type != ActionType.CLARIFY:
                merged_actions.append(
                    PlannedAction(
                        order=len(merged_actions) + 1,
                        action_type=target_type,
                        status=ActionStatus.IDENTIFIED,
                        description=incoming_act.description,
                        entities=entities.model_copy(deep=True),
                    )
                )
                existing_types.add(target_type)

        for idx, action in enumerate(merged_actions):
            action.order = idx + 1
            action.entities = entities.model_copy(deep=True)

        return merged_actions

    def _check_contact_ambiguities(
        self, user_id: str, entities: ExtractedEntities
    ) -> tuple[dict[str, list[dict[str, str]]], dict[str, list[dict[str, str]]]]:
        """Detect partial contact names matching multiple synthetic contacts for this user."""
        ambiguous: dict[str, list[dict[str, str]]] = {}
        matches_map: dict[str, list[dict[str, str]]] = {}

        names_to_check: list[str] = []
        if entities.contact_name:
            names_to_check.append(entities.contact_name)
        for p in entities.participants:
            if all(existing.lower() != p.lower() for existing in names_to_check):
                names_to_check.append(p)

        for name in names_to_check:
            matches = self.repository.search_contacts(user_id=user_id, query=name)
            matches_map[name] = matches
            if len(matches) > 1:
                exact_match = any(
                    m["name"].lower() == name.strip().lower() for m in matches
                )
                if not exact_match:
                    ambiguous[name] = matches

        return ambiguous, matches_map

    def _evaluate_actions(
        self,
        actions: list[PlannedAction],
        entities: ExtractedEntities,
        ambiguous_contacts: dict[str, list[dict[str, str]]],
        contact_matches_map: dict[str, list[dict[str, str]]],
        user_id: str,
        uncertain_card_fields: list[str],
        duplicate_contacts: list[dict[str, str]],
        preference_conflicts: list[str],
        preference_notes: list[str],
    ) -> tuple[list[PlannedAction], list[str]]:
        """Deterministically evaluate missing fields and status per action."""
        action_types_in_task = {a.action_type for a in actions}
        evaluated: list[PlannedAction] = []
        all_missing: list[str] = []

        for action in actions:
            missing: list[str] = []
            ambiguous_fields: list[str] = []
            simulated_result = None

            if action.action_type in {
                ActionType.SCHEDULE_MEETING,
                ActionType.UPDATE_MEETING,
            }:
                if not entities.meeting_date:
                    missing.append("meeting_date")
                if not entities.meeting_time:
                    missing.append("meeting_time")
                if not entities.participants and not entities.contact_name:
                    missing.append("participants")

            elif action.action_type == ActionType.DRAFT_EMAIL:
                if not entities.participants and not entities.contact_name:
                    missing.append("contact_name")
                if (
                    not entities.email_requirements
                    and ActionType.SCHEDULE_MEETING not in action_types_in_task
                    and ActionType.SAVE_CONTACT not in action_types_in_task
                ):
                    missing.append("email_requirements")

            elif action.action_type == ActionType.CREATE_REMINDER:
                if (
                    entities.reminder_minutes_before is None
                    and not entities.reminder_time_raw
                ):
                    missing.append("reminder_offset")
                if ActionType.SCHEDULE_MEETING in action_types_in_task:
                    if not entities.meeting_date:
                        missing.append("meeting_date")
                    if not entities.meeting_time:
                        missing.append("meeting_time")

            elif action.action_type == ActionType.SEARCH_CONTACT:
                if not entities.contact_name:
                    missing.append("contact_name")

            elif action.action_type == ActionType.SAVE_CONTACT:
                if not entities.contact_name:
                    missing.append("contact_name")

            if ambiguous_contacts and action.action_type in {
                ActionType.SCHEDULE_MEETING,
                ActionType.UPDATE_MEETING,
                ActionType.DRAFT_EMAIL,
                ActionType.SEARCH_CONTACT,
            }:
                ambiguous_fields = list(ambiguous_contacts.keys())

            for f in missing:
                if f not in all_missing:
                    all_missing.append(f)

            if missing:
                status = ActionStatus.MISSING_INFO
            elif ambiguous_fields:
                status = ActionStatus.NEEDS_CLARIFICATION
            elif action.action_type == ActionType.SAVE_CONTACT and (
                uncertain_card_fields or duplicate_contacts
            ):
                status = ActionStatus.NEEDS_CLARIFICATION
                ambiguous_fields = list(uncertain_card_fields) or ["duplicate_contact"]
            elif (
                action.action_type
                in {ActionType.SCHEDULE_MEETING, ActionType.UPDATE_MEETING}
                and preference_conflicts
            ):
                status = ActionStatus.NEEDS_CLARIFICATION
                ambiguous_fields = ["preference_conflict"]
            elif action.action_type in {
                ActionType.SAVE_PREFERENCE,
                ActionType.REMOVE_PREFERENCE,
            }:
                status = ActionStatus.SIMULATED_EXECUTED
                simulated_result = {"notes": preference_notes}
            elif action.action_type == ActionType.SEARCH_CONTACT:
                query = entities.contact_name or ""
                matches = contact_matches_map.get(
                    query, self.repository.search_contacts(user_id=user_id, query=query)
                )
                status = ActionStatus.SIMULATED_EXECUTED
                simulated_result = {"matches": matches, "count": len(matches)}
            else:
                status = ActionStatus.PLANNED

            evaluated.append(
                action.model_copy(
                    update={
                        "status": status,
                        "missing_fields": missing,
                        "ambiguous_fields": ambiguous_fields,
                        "simulated_result": simulated_result,
                    }
                )
            )

        return evaluated, all_missing

    @staticmethod
    def _build_clarification_questions(
        missing_fields: list[str],
        ambiguous_contacts: dict[str, list[dict[str, str]]],
        uncertain_card_fields: list[str],
        duplicate_contacts: list[dict[str, str]],
        preference_conflicts: list[str],
        llm_question: Optional[str],
        llm_ambiguous_refs: list[str],
    ) -> list[str]:
        questions: list[str] = []

        for raw_name, candidates in ambiguous_contacts.items():
            formatted = ", ".join(
                f"{c['name']} ({c['department']})" for c in candidates
            )
            questions.append(
                f"Multiple contacts match '{raw_name}': {formatted}. Which one did you mean?"
            )

        if uncertain_card_fields:
            questions.append(
                f"Some fields on the business card look uncertain ({', '.join(uncertain_card_fields)}). "
                "Please confirm or correct them before I save the contact."
            )

        if duplicate_contacts:
            dup_summary = ", ".join(
                f"{d['name']} ({d['email']})" for d in duplicate_contacts
            )
            questions.append(
                f"Possible duplicate contact already exists: {dup_summary}. "
                "Would you like me to update the existing contact or skip saving?"
            )

        for conflict in preference_conflicts:
            questions.append(
                f"{conflict} Should I adjust the time or override your preference?"
            )

        if missing_fields:
            readable = [FIELD_LABELS.get(f, f) for f in missing_fields]
            if len(readable) == 1:
                questions.append(f"What is the {readable[0]}?")
            else:
                joined = ", ".join(readable[:-1]) + f" and {readable[-1]}"
                questions.append(f"Please provide the {joined}.")

        if not questions and llm_ambiguous_refs:
            questions.append(
                llm_question
                or f"Could you clarify what you meant by: {', '.join(llm_ambiguous_refs)}?"
            )
        elif not questions and llm_question and (missing_fields or ambiguous_contacts):
            questions.append(llm_question)

        return questions

    @staticmethod
    def _determine_task_status(
        evaluated_actions: list[PlannedAction],
        all_missing: list[str],
        ambiguous_contacts: dict[str, list[dict[str, str]]],
        has_clarification: bool,
    ) -> TaskStatus:
        if all_missing:
            return TaskStatus.AWAITING_INFO
        if ambiguous_contacts or has_clarification:
            return TaskStatus.AWAITING_CLARIFICATION
        if all(a.status == ActionStatus.SIMULATED_EXECUTED for a in evaluated_actions):
            return TaskStatus.SIMULATED_COMPLETED
        return TaskStatus.READY_FOR_CONFIRMATION

    @staticmethod
    def _compose_response_text(
        evaluated_actions: list[PlannedAction],
        entities: ExtractedEntities,
        clarification_questions: list[str],
        task_status: TaskStatus,
        contact_matches_map: dict[str, list[dict[str, str]]],
        applied_preferences: dict[str, str],
        active_card: Optional[ExtractedBusinessCard],
    ) -> tuple[str, str]:
        if (
            len(evaluated_actions) == 1
            and evaluated_actions[0].action_type == ActionType.SEARCH_CONTACT
            and evaluated_actions[0].status == ActionStatus.SIMULATED_EXECUTED
        ):
            query = entities.contact_name or ""
            matches = contact_matches_map.get(query, [])
            if not matches:
                return (
                    f"No contact found matching '{query}' in your directory.",
                    "Simulated read-only contact search completed.",
                )
            c = matches[0]
            return (
                f"Found contact: {c['name']} ({c['department']}) — {c['email']}, {c['phone']}.",
                "Simulated read-only contact search completed.",
            )

        pref_note = ""
        if applied_preferences:
            pref_items = ", ".join(f"{k}={v}" for k, v in applied_preferences.items())
            pref_note = f" [Applied preferences: {pref_items}]"

        card_note = ""
        if active_card is not None and active_card.name:
            card_note = (
                f" Extracted card: {active_card.name}"
                + (f" ({active_card.email})" if active_card.email else "")
                + "."
            )

        if clarification_questions:
            action_summary = ", ".join(a.description for a in evaluated_actions)
            msg = (
                f"I understood your request ({action_summary})."
                + card_note
                + " "
                + " ".join(clarification_questions)
                + pref_note
            )
            note = "No external actions were executed because clarification or missing info is required."
            return msg, note

        if task_status == TaskStatus.READY_FOR_CONFIRMATION:
            details: list[str] = []
            if entities.participants:
                details.append(f"with {', '.join(entities.participants)}")
            if entities.meeting_date:
                details.append(f"on {entities.meeting_date}")
            if entities.meeting_time:
                details.append(f"at {entities.meeting_time}")
            if entities.meeting_duration_minutes:
                details.append(f"for {entities.meeting_duration_minutes} minutes")
            if entities.reminder_minutes_before is not None:
                details.append(
                    f"with a reminder {entities.reminder_minutes_before} minutes before"
                )
            plan_summary = " ".join(details)
            actions_list = "; ".join(
                f"{a.order}. {a.description}" for a in evaluated_actions
            )
            msg = (
                f"Your plan is ready ({actions_list})."
                + card_note
                + (f" Details: {plan_summary}." if plan_summary else "")
                + pref_note
                + " Would you like to confirm?"
            )
            note = "Actions are planned and awaiting your confirmation; nothing has been executed yet."
            return msg, note

        return (
            "Request processed." + pref_note,
            "Actions identified without execution.",
        )
