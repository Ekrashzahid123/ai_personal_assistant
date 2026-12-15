"""Pytest suite for Feature 2: Contextual Conversation, State Updates, Isolation, and Restart Persistence."""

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
    TaskStatus,
)
from app.services.llm_service import LLMService


class ContextAwareStubLLM(LLMService):
    """Stub LLM simulating contextual understanding across multi-turn conversations."""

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

        if "schedule a meeting with ahmed khan on monday" in text:
            return LLMStructuredResponse(
                is_follow_up=False,
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SCHEDULE_MEETING,
                        description="Schedule meeting with Ahmed Khan",
                    )
                ],
                merged_entities=ExtractedEntities(
                    contact_name="Ahmed Khan",
                    participants=["Ahmed Khan"],
                    meeting_date_raw="Monday",
                ),
            )

        if "make it 2 pm" in text:
            return LLMStructuredResponse(
                is_follow_up=True,
                operation_mode="update_existing",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.UPDATE_MEETING,
                        description="Update meeting time to 2 PM",
                    )
                ],
                merged_entities=ExtractedEntities(meeting_time_raw="2 PM"),
            )

        if "make it 4 pm" in text:
            return LLMStructuredResponse(
                is_follow_up=True,
                operation_mode="update_existing",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.UPDATE_MEETING,
                        description="Update meeting time to 4 PM",
                    )
                ],
                merged_entities=ExtractedEntities(meeting_time_raw="4 PM"),
            )

        if "move it to tuesday and add usman" in text:
            return LLMStructuredResponse(
                is_follow_up=True,
                operation_mode="update_existing",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.UPDATE_MEETING,
                        description="Move meeting to Tuesday and add Usman",
                    )
                ],
                merged_entities=ExtractedEntities(meeting_date_raw="Tuesday"),
                participants_to_add=["Usman"],
            )

        if "find sara's contact" in text:
            return LLMStructuredResponse(
                is_follow_up=False,
                operation_mode="interruption_query",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SEARCH_CONTACT,
                        description="Find Sara's contact",
                    )
                ],
                merged_entities=ExtractedEntities(contact_name="Sara"),
            )

        if "yes" in text or "confirm" in text:
            return LLMStructuredResponse(
                is_follow_up=True,
                operation_mode="confirm_existing",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.CONFIRM_TASK,
                        description="Confirm pending task",
                    )
                ],
            )

        if "schedule a meeting with bilal" in text:
            return LLMStructuredResponse(
                is_follow_up=False,
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SCHEDULE_MEETING,
                        description="Schedule meeting with Bilal Raza",
                    )
                ],
                merged_entities=ExtractedEntities(
                    contact_name="Bilal Raza",
                    participants=["Bilal Raza"],
                    meeting_date_raw="tomorrow",
                    meeting_time_raw="11 AM",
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
            llm_clarification_question="Could you clarify what you would like to do?",
        )


def build_app(db_url: str):
    settings = Settings(
        DATABASE_URL=db_url,
        GEMINI_API_KEY="test-key",
        DEFAULT_TIMEZONE="Asia/Karachi",
    )
    engine = create_db_engine(db_url)
    return create_app(
        settings=settings,
        engine_override=engine,
        llm_service_override=ContextAwareStubLLM(),
    ), engine


def test_contextual_follow_up_updates_without_duplication(tmp_path):
    """Multi-turn follow-up updates time, date, and participants without creating duplicate tasks."""
    db_url = f"sqlite:///{tmp_path / 'conv.db'}"
    app, engine = build_app(db_url)

    try:
        with TestClient(app) as client:
            # Turn 1: Missing time
            r1 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-1",
                    "message": "Schedule a meeting with Ahmed Khan on Monday.",
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["task_status"] == TaskStatus.AWAITING_INFO.value
            assert "meeting_time" in d1["missing_information"]
            monday_date = d1["extracted_entities"]["meeting_date"]
            assert monday_date is not None

            # Turn 2: Provide missing time
            r2 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-1",
                    "message": "Make it 2 PM.",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["is_follow_up"] is True
            assert d2["task_status"] == TaskStatus.READY_FOR_CONFIRMATION.value
            assert d2["extracted_entities"]["meeting_date"] == monday_date
            assert d2["extracted_entities"]["meeting_time"] == "14:00"
            assert len(d2["actions"]) == 1  # No duplicate meeting action

            # Turn 3: Change time
            r3 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-1",
                    "message": "Actually, make it 4 PM.",
                },
            )
            assert r3.status_code == 200
            assert r3.json()["extracted_entities"]["meeting_time"] == "16:00"
            assert len(r3.json()["actions"]) == 1

            # Turn 4: Interruption query does NOT overwrite pending meeting
            r_int = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-1",
                    "message": "Wait, find Sara's contact.",
                },
            )
            assert r_int.status_code == 200
            assert "Sara Malik" in r_int.json()["assistant_message"]

            # Turn 5: Correction updating date and adding Usman
            r4 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-1",
                    "message": "Actually, move it to Tuesday and add Usman.",
                },
            )
            assert r4.status_code == 200
            d4 = r4.json()
            assert d4["is_follow_up"] is True
            assert len(d4["actions"]) == 1  # Still a single meeting task
            assert d4["extracted_entities"]["meeting_date"] != monday_date
            assert d4["extracted_entities"]["meeting_time"] == "16:00"
            assert d4["extracted_entities"]["participants"] == ["Ahmed Khan", "Usman"]

            # Turn 6: Confirm simulated execution
            r5 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-1",
                    "message": "Yes, confirm.",
                },
            )
            assert r5.status_code == 200
            d5 = r5.json()
            assert d5["task_status"] == TaskStatus.SIMULATED_COMPLETED.value
            assert d5["actions"][0]["status"] == ActionStatus.SIMULATED_EXECUTED.value
    finally:
        engine.dispose()


def test_separate_conversations_and_user_isolation(tmp_path):
    """Conversations remain isolated from each other and across distinct users."""
    db_url = f"sqlite:///{tmp_path / 'isolation.db'}"
    app, engine = build_app(db_url)

    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-a",
                    "message": "Schedule a meeting with Ahmed Khan on Monday.",
                },
            )
            assert r1.status_code == 200

            r2 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-b",
                    "message": "Schedule a meeting with Bilal Raza at 11 AM tomorrow.",
                },
            )
            assert r2.status_code == 200
            assert r2.json()["extracted_entities"]["participants"] == ["Bilal Raza"]

            # Different user attempting to post into user_1's conversation is blocked (403)
            cross_post = client.post(
                "/chat",
                json={
                    "user_id": "user_2",
                    "conversation_id": "conv-a",
                    "message": "Make it 2 PM.",
                },
            )
            assert cross_post.status_code == 403

            # Different user attempting to read user_1's conversation history is blocked (403)
            cross_get = client.get(
                "/conversations/conv-a",
                params={"user_id": "user_2"},
            )
            assert cross_get.status_code == 403
    finally:
        engine.dispose()


def test_persistence_across_application_restart(tmp_path):
    """Conversation messages and pending task survive an app restart using SQLite."""
    db_url = f"sqlite:///{tmp_path / 'restart.db'}"

    # First application lifecycle
    app1, engine1 = build_app(db_url)
    try:
        with TestClient(app1) as client1:
            r1 = client1.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-persist",
                    "message": "Schedule a meeting with Ahmed Khan on Monday.",
                },
            )
            assert r1.status_code == 200
    finally:
        engine1.dispose()

    # Second application lifecycle (simulating server restart)
    app2, engine2 = build_app(db_url)
    try:
        with TestClient(app2) as client2:
            hist = client2.get(
                "/conversations/conv-persist",
                params={"user_id": "user_1"},
            )
            assert hist.status_code == 200
            hist_data = hist.json()
            assert len(hist_data["messages"]) == 2
            assert hist_data["pending_task"]["status"] == TaskStatus.AWAITING_INFO.value
            assert hist_data["pending_task"]["entities"]["participants"] == ["Ahmed Khan"]

            # Follow-up after restart continues the same task seamlessly
            r2 = client2.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "conv-persist",
                    "message": "Make it 2 PM.",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["is_follow_up"] is True
            assert d2["extracted_entities"]["meeting_time"] == "14:00"
            assert d2["extracted_entities"]["participants"] == ["Ahmed Khan"]
            assert d2["task_status"] == TaskStatus.READY_FOR_CONFIRMATION.value
    finally:
        engine2.dispose()
