"""Pytest suite for Feature 3: Persistent Cross-Session Memory & Conflict Resolution."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.database.connection import create_db_engine
from app.main import create_app
from app.models.schemas import (
    ActionStatus,
    ActionType,
    ExtractedEntities,
    LLMPlannedAction,
    LLMStructuredResponse,
    PreferenceOperation,
    TaskStatus,
)
from app.services.llm_service import LLMService


class MemoryStubLLM(LLMService):
    """Stub LLM simulating preference extraction, updates, removals, and scheduling."""

    def __init__(self) -> None:
        super().__init__(settings=Settings(GEMINI_API_KEY="test-key"))
        self.seen_active_preferences: list[dict[str, str] | None] = []

    def analyze_request(
        self,
        user_message: str,
        context_messages,
        pending_task,
        current_datetime_iso: str,
        timezone_name: str,
        active_preferences=None,
    ) -> LLMStructuredResponse:
        self.seen_active_preferences.append(active_preferences)
        text = user_message.lower()

        if "never schedule my internal meetings before 11 am" in text:
            return LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SAVE_PREFERENCE,
                        description="Save internal meeting earliest time and default duration",
                    )
                ],
                preference_operations=[
                    PreferenceOperation(
                        op="set",
                        key="internal_meeting_earliest_time",
                        value="11:00",
                        category="scheduling",
                        source_text=user_message,
                    ),
                    PreferenceOperation(
                        op="set",
                        key="default_meeting_duration_minutes",
                        value="30",
                        category="scheduling",
                        source_text=user_message,
                    ),
                ],
            )

        if "keep my meetings to 45 minutes" in text:
            return LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SAVE_PREFERENCE,
                        description="Update default meeting duration to 45 minutes",
                    )
                ],
                preference_operations=[
                    PreferenceOperation(
                        op="set",
                        key="default_meeting_duration_minutes",
                        value="45",
                        category="scheduling",
                        source_text=user_message,
                    )
                ],
            )

        if "forget my default meeting duration" in text:
            return LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.REMOVE_PREFERENCE,
                        description="Remove default meeting duration preference",
                    )
                ],
                preference_operations=[
                    PreferenceOperation(
                        op="remove",
                        key="default_meeting_duration_minutes",
                    )
                ],
            )

        if "development team" in text and "9 am" in text:
            return LLMStructuredResponse(
                operation_mode="new_task",
                is_internal_meeting=True,
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SCHEDULE_MEETING,
                        description="Schedule meeting with development team at 9 AM",
                    )
                ],
                merged_entities=ExtractedEntities(
                    participants=["Development Team"],
                    meeting_date_raw="tomorrow",
                    meeting_time_raw="9 AM",
                    is_internal_meeting=True,
                ),
            )

        if "development team" in text:
            return LLMStructuredResponse(
                operation_mode="new_task",
                is_internal_meeting=True,
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SCHEDULE_MEETING,
                        description="Schedule meeting with development team",
                    )
                ],
                merged_entities=ExtractedEntities(
                    participants=["Development Team"],
                    meeting_date_raw="tomorrow",
                    is_internal_meeting=True,
                ),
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
            llm_clarification_question="Please clarify.",
        )


def build_memory_app(db_url: str, stub: MemoryStubLLM):
    settings = Settings(
        DATABASE_URL=db_url,
        GEMINI_API_KEY="test-key",
        DEFAULT_TIMEZONE="Asia/Karachi",
    )
    engine = create_db_engine(db_url)
    return create_app(
        settings=settings,
        engine_override=engine,
        llm_service_override=stub,
    ), engine


def test_persistent_memory_across_sessions_and_restart(tmp_path):
    """Preferences stored in Session 1 apply in Session 2 after app restart without old history."""
    db_url = f"sqlite:///{tmp_path / 'memory.db'}"

    # Session 1 on App Instance 1
    stub1 = MemoryStubLLM()
    app1, engine1 = build_memory_app(db_url, stub1)
    try:
        with TestClient(app1) as client1:
            r1 = client1.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "sess-1",
                    "message": "Never schedule my internal meetings before 11 AM, and keep them to 30 minutes by default.",
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["actions"][0]["action_type"] == ActionType.SAVE_PREFERENCE.value
            assert d1["actions"][0]["status"] == ActionStatus.SIMULATED_EXECUTED.value
            assert d1["applied_preferences"] == {
                "internal_meeting_earliest_time": "11:00",
                "default_meeting_duration_minutes": "30",
            }
    finally:
        engine1.dispose()

    # Session 2 on App Instance 2 (simulating full application restart, brand-new conversation)
    stub2 = MemoryStubLLM()
    app2, engine2 = build_memory_app(db_url, stub2)
    try:
        with TestClient(app2) as client2:
            # Verify GET /preferences returns saved rules
            prefs_resp = client2.get("/preferences", params={"user_id": "user_1"})
            assert prefs_resp.status_code == 200
            keys = {p["preference_key"]: p["preference_value"] for p in prefs_resp.json()["preferences"]}
            assert keys["internal_meeting_earliest_time"] == "11:00"
            assert keys["default_meeting_duration_minutes"] == "30"

            # New session scheduling internal meeting applies 30-min default & 11:00 rule
            r2 = client2.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "sess-2",
                    "message": "Schedule a meeting with the development team tomorrow.",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["extracted_entities"]["meeting_duration_minutes"] == 30
            assert d2["applied_preferences"]["default_meeting_duration_minutes"] == "30"
            assert d2["applied_preferences"]["internal_meeting_earliest_time"] == "11:00"
            assert stub2.seen_active_preferences[-1]["internal_meeting_earliest_time"] == "11:00"

            # Conflict detection when user asks for 9 AM internal meeting (< 11:00 rule)
            r_conflict = client2.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "sess-3",
                    "message": "Schedule a meeting with the development team tomorrow at 9 AM.",
                },
            )
            assert r_conflict.status_code == 200
            dc = r_conflict.json()
            assert dc["task_status"] == TaskStatus.AWAITING_CLARIFICATION.value
            assert len(dc["preference_conflicts"]) == 1
            assert "11:00" in dc["assistant_message"]
    finally:
        engine2.dispose()


def test_preference_update_removal_and_user_isolation(tmp_path):
    """Supports updating conflicting defaults, removing rules, and isolating per user."""
    db_url = f"sqlite:///{tmp_path / 'memory_ops.db'}"
    stub = MemoryStubLLM()
    app, engine = build_memory_app(db_url, stub)

    try:
        with TestClient(app) as client:
            client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "message": "Never schedule my internal meetings before 11 AM, and keep them to 30 minutes by default.",
                },
            )

            # Update existing duration preference -> reports conflict resolution 30 -> 45
            upd = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "message": "Keep my meetings to 45 minutes by default.",
                },
            )
            assert upd.status_code == 200
            assert any("30" in c and "45" in c for c in upd.json()["preference_conflicts"])

            # user_2 must NOT inherit or see user_1's preferences
            u2_prefs = client.get("/preferences", params={"user_id": "user_2"})
            assert u2_prefs.status_code == 200
            assert u2_prefs.json()["preferences"] == []

            # Remove preference via natural language
            rem = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "message": "Forget my default meeting duration.",
                },
            )
            assert rem.status_code == 200
            prefs_after = client.get("/preferences", params={"user_id": "user_1"}).json()["preferences"]
            assert [p["preference_key"] for p in prefs_after] == ["internal_meeting_earliest_time"]

            # Remove remaining preference via DELETE endpoint
            del_resp = client.delete(
                "/preferences/internal_meeting_earliest_time",
                params={"user_id": "user_1"},
            )
            assert del_resp.status_code == 200
            assert client.get("/preferences", params={"user_id": "user_1"}).json()["preferences"] == []
    finally:
        engine.dispose()
