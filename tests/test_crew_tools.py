"""Pytest suite for Feature 6: CrewAI Tool Execution, Action Chaining, Approval Gates, and Isolation."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.database.connection import create_db_engine, create_session_factory, init_db
from app.database.repository import AssistantRepository
from app.main import create_app
from app.models.schemas import (
    ActionStatus,
    ActionType,
    ExtractedEntities,
    LLMPlannedAction,
    LLMStructuredResponse,
    TaskStatus,
)
from app.services.crew_service import CrewExecutionError, CrewExecutionService
from app.services.llm_service import LLMService
from app.tools import ToolAuditLog, build_user_scoped_tools


class CrewWorkflowStubLLM(LLMService):
    """Stub LLM simulating multi-action planning, confirmation, and updates."""

    def __init__(self) -> None:
        super().__init__(settings=Settings(GEMINI_API_KEY="test-key"))

    def analyze_request(
        self,
        user_message: str,
        context_messages,
        pending_task,
        current_datetime_iso: str,
        timezone_name: str,
        active_preferences=None,
    ) -> LLMStructuredResponse:
        text = user_message.lower()

        if "schedule a meeting with usman tariq" in text:
            return LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SCHEDULE_MEETING,
                        description="Schedule meeting with Usman Tariq",
                    ),
                    LLMPlannedAction(
                        order=2,
                        action_type=ActionType.DRAFT_EMAIL,
                        description="Draft follow-up email to Usman Tariq",
                        depends_on_order=1,
                    ),
                    LLMPlannedAction(
                        order=3,
                        action_type=ActionType.CREATE_REMINDER,
                        description="Remind me 1 hour before meeting",
                        depends_on_order=1,
                    ),
                ],
                merged_entities=ExtractedEntities(
                    contact_name="Usman Tariq",
                    participants=["Usman Tariq"],
                    meeting_date_raw="tomorrow",
                    meeting_time_raw="2 PM",
                    reminder_time_raw="1 hour before",
                    email_requirements="Meeting follow-up",
                ),
            )

        if "move the meeting to 4 pm" in text:
            return LLMStructuredResponse(
                is_follow_up=True,
                operation_mode="update_existing",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.UPDATE_MEETING,
                        description="Reschedule meeting to 4 PM",
                    )
                ],
                merged_entities=ExtractedEntities(meeting_time_raw="4 PM"),
            )

        if "yes" in text or "confirm" in text:
            return LLMStructuredResponse(
                is_follow_up=True,
                operation_mode="confirm_existing",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.CONFIRM_TASK,
                        description="Confirm pending actions",
                    )
                ],
            )

        return LLMStructuredResponse(
            operation_mode="unclear",
            actions=[
                LLMPlannedAction(
                    order=1,
                    action_type=ActionType.CLARIFY,
                    description="Clarify",
                )
            ],
            llm_clarification_question="Please clarify your request.",
        )


def test_all_crewai_tools_mutate_sqlite_and_isolate_users(tmp_path):
    """All 4 tool capabilities (5 CrewAI BaseTools) mutate SQLite cleanly and isolate users."""
    db_url = f"sqlite:///{tmp_path / 'tools_direct.db'}"
    engine = create_db_engine(db_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    db = session_factory()

    try:
        repo = AssistantRepository(db)
        audit_u1 = ToolAuditLog()
        tools_u1 = build_user_scoped_tools(
            repository=repo,
            user_id="user_1",
            task_id="task-tools-1",
            audit_log=audit_u1,
        )

        # 1. Search or create a contact
        search_out = tools_u1["search_contact"]._run(query="Usman")
        assert "usman.tariq@axiscyber.test" in search_out

        tools_u1["save_contact"]._run(
            name="Tariq Mahmood",
            email="tariq@partner.test",
            department="Partner Org",
            phone="+92-300-4445555",
        )

        # 2. Create or update a meeting
        tools_u1["create_or_update_meeting"]._run(
            title="Product Sync",
            meeting_date="2026-12-20",
            meeting_time="14:00",
            duration_minutes=30,
            participants=["Usman Tariq"],
            is_internal=True,
        )

        # 3. Create a task or reminder
        tools_u1["create_reminder"]._run(
            description="Prepare agenda",
            remind_at_date="2026-12-20",
            minutes_before=60,
            meeting_time="14:00",
        )

        # 4. Draft an email (must store status='draft', never 'sent')
        draft_out = tools_u1["draft_email"]._run(
            recipient_name="Usman Tariq",
            subject="Sync Follow-up",
            body="Looking forward to our sync.",
        )
        assert '"sent": false' in draft_out.lower()

        assert len(audit_u1.events) == 5
        assert len(repo.list_meetings("user_1")) == 1
        assert repo.list_reminders("user_1")[0]["remind_at_time"] == "13:00"
        assert repo.list_email_drafts("user_1")[0]["status"] == "draft"
        assert repo.list_email_drafts("user_1")[0]["recipient_email"] == "usman.tariq@axiscyber.test"
        assert len(repo.search_contacts("user_1", "Tariq Mahmood")) == 1

        # Strict user isolation: user_2 cannot see user_1's tools data
        assert repo.list_meetings("user_2") == []
        assert repo.list_reminders("user_2") == []
        assert repo.list_email_drafts("user_2") == []
        assert repo.search_contacts("user_2", "Tariq Mahmood") == []
    finally:
        db.close()
        engine.dispose()


def test_approval_gate_chaining_draft_and_reapproval_after_change(tmp_path):
    """Mutations wait for approval, drafts stay drafts, and edits to approved actions require re-approval."""
    db_url = f"sqlite:///{tmp_path / 'crew_flow.db'}"
    settings = Settings(
        DATABASE_URL=db_url,
        GEMINI_API_KEY="test-key",
        DEFAULT_TIMEZONE="Asia/Karachi",
    )
    engine = create_db_engine(db_url)
    app = create_app(
        settings=settings,
        engine_override=engine,
        llm_service_override=CrewWorkflowStubLLM(),
    )

    try:
        with TestClient(app) as client:
            # Turn 1: Plan multi-step chain — NO DB writes before approval!
            r1 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "crew-conv-1",
                    "message": "Schedule a meeting with Usman Tariq tomorrow at 2 PM, draft a follow-up email, and remind me 1 hour before.",
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["task_status"] == TaskStatus.READY_FOR_CONFIRMATION.value

            ws_before = client.get("/workspace", params={"user_id": "user_1"}).json()
            assert ws_before["meetings"] == []
            assert ws_before["email_drafts"] == []
            assert ws_before["reminders"] == []

            # Turn 2: Explicit approval executes CrewAI tool chain and writes to SQLite
            r2 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "crew-conv-1",
                    "message": "Yes, confirm.",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["task_status"] == TaskStatus.SIMULATED_COMPLETED.value
            assert all(a["status"] == ActionStatus.SIMULATED_EXECUTED.value for a in d2["actions"])

            ws_after = client.get("/workspace", params={"user_id": "user_1"}).json()
            assert len(ws_after["meetings"]) == 1
            meeting_id = ws_after["meetings"][0]["id"]
            assert ws_after["meetings"][0]["meeting_time"] == "14:00"
            assert ws_after["meetings"][0]["status"] == "scheduled"
            assert len(ws_after["email_drafts"]) == 1
            assert ws_after["email_drafts"][0]["status"] == "draft"
            assert ws_after["email_drafts"][0]["recipient_email"] == "usman.tariq@axiscyber.test"
            assert len(ws_after["reminders"]) == 1
            assert ws_after["reminders"][0]["remind_at_time"] == "13:00"

            # Turn 3: Modifying an approved action resets status and MUST require re-approval
            r3 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "crew-conv-1",
                    "message": "Actually, move the meeting to 4 PM.",
                },
            )
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["task_status"] == TaskStatus.READY_FOR_CONFIRMATION.value
            assert "Would you like to confirm?" in d3["assistant_message"]

            # DB must NOT be mutated until user re-approves!
            ws_pending_reapproval = client.get("/workspace", params={"user_id": "user_1"}).json()
            assert ws_pending_reapproval["meetings"][0]["meeting_time"] == "14:00"

            # Turn 4: Re-confirm updates the existing records cleanly without duplicates
            r4 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "crew-conv-1",
                    "message": "Yes, confirm.",
                },
            )
            assert r4.status_code == 200
            assert r4.json()["task_status"] == TaskStatus.SIMULATED_COMPLETED.value

            ws_updated = client.get("/workspace", params={"user_id": "user_1"}).json()
            assert len(ws_updated["meetings"]) == 1
            assert ws_updated["meetings"][0]["id"] == meeting_id
            assert ws_updated["meetings"][0]["meeting_time"] == "16:00"
            assert ws_updated["meetings"][0]["status"] == "updated"
            assert len(ws_updated["reminders"]) == 1
            assert ws_updated["reminders"][0]["remind_at_time"] == "15:00"

            # User isolation check on /workspace
            ws_u2 = client.get("/workspace", params={"user_id": "user_2"}).json()
            assert ws_u2["meetings"] == []
            assert ws_u2["email_drafts"] == []
            assert ws_u2["reminders"] == []
    finally:
        engine.dispose()


def test_crew_execution_error_does_not_claim_success(tmp_path):
    """When CrewExecutionService fails, HTTP 502 is returned and task stays unexecuted."""
    db_url = f"sqlite:///{tmp_path / 'crew_fail.db'}"
    settings = Settings(
        DATABASE_URL=db_url,
        GEMINI_API_KEY="test-key",
        DEFAULT_TIMEZONE="Asia/Karachi",
    )
    engine = create_db_engine(db_url)

    def failing_runner(_task_state, _tools_map):
        raise CrewExecutionError("Simulated CrewAI execution failure.")

    app = create_app(
        settings=settings,
        engine_override=engine,
        llm_service_override=CrewWorkflowStubLLM(),
        crew_service_override=CrewExecutionService(
            settings=settings,
            crew_runner=failing_runner,
        ),
    )

    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "crew-fail-1",
                    "message": "Schedule a meeting with Usman Tariq tomorrow at 2 PM.",
                },
            )
            assert r1.status_code == 200
            assert r1.json()["task_status"] == TaskStatus.READY_FOR_CONFIRMATION.value

            r2 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "crew-fail-1",
                    "message": "Yes, confirm.",
                },
            )
            assert r2.status_code == 502

            ws = client.get("/workspace", params={"user_id": "user_1"}).json()
            assert ws["meetings"] == []
            hist = client.get(
                "/conversations/crew-fail-1", params={"user_id": "user_1"}
            ).json()
            assert hist["pending_task"]["status"] == TaskStatus.READY_FOR_CONFIRMATION.value
    finally:
        engine.dispose()
