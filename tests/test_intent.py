"""Pytest suite for Feature 1: Intelligent Request Understanding & Date/Input validation."""

from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import pytest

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
from app.services.llm_service import LLMService, LLMServiceError
from app.utils.date_parser import normalize_time, parse_reminder_minutes, resolve_date


class StubLLMService(LLMService):
    """Deterministic stub replacing live Gemini calls during unit/API tests."""

    def __init__(self, responses_by_substring: dict[str, LLMStructuredResponse]) -> None:
        super().__init__(settings=Settings(GEMINI_API_KEY="test-key"))
        self.responses = responses_by_substring

    def analyze_request(
        self,
        user_message: str,
        context_messages,
        pending_task,
        current_datetime_iso: str,
        timezone_name: str,
        active_preferences=None,
    ) -> LLMStructuredResponse:
        for key, resp in self.responses.items():
            if key.lower() in user_message.lower():
                return resp
        return LLMStructuredResponse(
            operation_mode="unclear",
            actions=[
                LLMPlannedAction(
                    order=1,
                    action_type=ActionType.CLARIFY,
                    description="Clarify request",
                )
            ],
            llm_clarification_question="Could you clarify your request?",
        )


def make_test_client(tmp_path, llm_service: LLMService):
    db_file = tmp_path / "test_intent.db"
    settings = Settings(
        DATABASE_URL=f"sqlite:///{db_file}",
        GEMINI_API_KEY="test-key",
        DEFAULT_TIMEZONE="Asia/Karachi",
    )
    engine = create_db_engine(settings.DATABASE_URL)
    app = create_app(
        settings=settings,
        engine_override=engine,
        llm_service_override=llm_service,
    )
    return TestClient(app), engine


def test_single_action_contact_search(tmp_path):
    """Single-action unambiguous contact search runs in simulation mode."""
    llm = StubLLMService(
        {
            "find usman": LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SEARCH_CONTACT,
                        description="Find Usman's contact details",
                        entities=ExtractedEntities(contact_name="Usman"),
                    )
                ],
                merged_entities=ExtractedEntities(contact_name="Usman"),
            )
        }
    )

    client, engine = make_test_client(tmp_path, llm)
    try:
        with client:
            resp = client.post(
                "/chat",
                json={"user_id": "user_1", "message": "Find Usman's contact."},
            )
    finally:
        engine.dispose()

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["actions"]) == 1
    assert data["actions"][0]["action_type"] == "search_contact"
    assert data["actions"][0]["status"] == ActionStatus.SIMULATED_EXECUTED.value
    assert data["actions"][0]["simulated_result"]["count"] == 1
    assert "Usman Tariq" in data["assistant_message"]


def test_single_action_complete_meeting_request_awaits_confirmation(tmp_path):
    """Complete meeting request is planned cleanly without claiming execution."""
    llm = StubLLMService(
        {
            "schedule a meeting with usman tariq": LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SCHEDULE_MEETING,
                        description="Schedule meeting with Usman Tariq",
                    )
                ],
                merged_entities=ExtractedEntities(
                    contact_name="Usman Tariq",
                    participants=["Usman Tariq"],
                    meeting_date_raw="tomorrow",
                    meeting_time_raw="2 PM",
                ),
            )
        }
    )

    client, engine = make_test_client(tmp_path, llm)
    try:
        with client:
            resp = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "message": "Schedule a meeting with Usman Tariq at 2 PM tomorrow.",
                },
            )
    finally:
        engine.dispose()

    assert resp.status_code == 200
    data = resp.json()
    assert data["task_status"] == TaskStatus.READY_FOR_CONFIRMATION.value
    assert data["actions"][0]["status"] == ActionStatus.PLANNED.value
    assert data["extracted_entities"]["meeting_time"] == "14:00"
    assert data["extracted_entities"]["meeting_date"] is not None
    assert data["missing_information"] == []
    assert "Would you like to confirm?" in data["assistant_message"]


def test_multi_action_request_missing_time_and_ambiguous_contact(tmp_path):
    """Multi-action request detects order, missing meeting_time, and ambiguous 'Ahmed'."""
    llm = StubLLMService(
        {
            "prepare a follow-up email": LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SCHEDULE_MEETING,
                        description="Schedule meeting with Ahmed",
                    ),
                    LLMPlannedAction(
                        order=2,
                        action_type=ActionType.DRAFT_EMAIL,
                        description="Draft follow-up email",
                        depends_on_order=1,
                    ),
                    LLMPlannedAction(
                        order=3,
                        action_type=ActionType.CREATE_REMINDER,
                        description="Create reminder one hour before meeting",
                        depends_on_order=1,
                    ),
                ],
                merged_entities=ExtractedEntities(
                    contact_name="Ahmed",
                    participants=["Ahmed"],
                    meeting_date_raw="tomorrow",
                    meeting_time_raw=None,
                    reminder_time_raw="one hour before",
                ),
            )
        }
    )

    client, engine = make_test_client(tmp_path, llm)
    try:
        with client:
            resp = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "message": (
                        "Schedule a meeting with Ahmed tomorrow, prepare a follow-up email "
                        "and remind me one hour before."
                    ),
                },
            )
    finally:
        engine.dispose()

    assert resp.status_code == 200
    data = resp.json()
    assert [a["action_type"] for a in data["actions"]] == [
        "schedule_meeting",
        "draft_email",
        "create_reminder",
    ]
    assert [a["order"] for a in data["actions"]] == [1, 2, 3]
    assert data["extracted_entities"]["reminder_minutes_before"] == 60
    assert "meeting_time" in data["missing_information"]
    assert "Ahmed" in data["ambiguous_contacts"]
    assert len(data["ambiguous_contacts"]["Ahmed"]) == 2
    assert data["task_status"] == TaskStatus.AWAITING_INFO.value
    # Never executed when required info is missing
    assert all(a["status"] != ActionStatus.SIMULATED_EXECUTED.value for a in data["actions"])


def test_ambiguous_contact_search_asks_clarification(tmp_path):
    """Searching for 'Ahmed' detects multiple synthetic matches and asks clarification."""
    llm = StubLLMService(
        {
            "find ahmed": LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SEARCH_CONTACT,
                        description="Search contact for Ahmed",
                    )
                ],
                merged_entities=ExtractedEntities(contact_name="Ahmed"),
            )
        }
    )

    client, engine = make_test_client(tmp_path, llm)
    try:
        with client:
            resp = client.post(
                "/chat",
                json={"user_id": "user_1", "message": "Find Ahmed's contact."},
            )
    finally:
        engine.dispose()

    assert resp.status_code == 200
    data = resp.json()
    assert "Ahmed" in data["ambiguous_contacts"]
    assert data["actions"][0]["status"] == ActionStatus.NEEDS_CLARIFICATION.value
    assert data["task_status"] == TaskStatus.AWAITING_CLARIFICATION.value
    assert "Ahmed Khan" in data["assistant_message"]
    assert "Ahmed Ali" in data["assistant_message"]


def test_invalid_input_rejected(tmp_path):
    """Blank messages, missing fields, and invalid timezones are rejected cleanly."""
    llm = StubLLMService({})
    client, engine = make_test_client(tmp_path, llm)
    try:
        with client:
            blank_msg = client.post(
                "/chat",
                json={"user_id": "user_1", "message": "   "},
            )
            assert blank_msg.status_code == 422

            blank_user = client.post(
                "/chat",
                json={"user_id": "  ", "message": "Hello"},
            )
            assert blank_user.status_code == 422

            bad_tz = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "message": "Schedule a meeting",
                    "timezone": "Mars/Olympus",
                },
            )
            assert bad_tz.status_code == 400
    finally:
        engine.dispose()


def test_incomplete_or_invalid_llm_output_handling(tmp_path):
    """LLMService rejects empty choices, malformed JSON, and incomplete parsed objects."""
    # Case 1: Empty response from Gemini SDK
    empty_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(parsed=None, text=None)
        )
    )
    service_empty = LLMService(
        settings=Settings(GEMINI_API_KEY="test-key"), client=empty_client
    )
    with pytest.raises(LLMServiceError):
        service_empty.analyze_request("hi", [], None, "2026-12-15T10:00:00+05:00", "UTC")

    # Case 2: Invalid JSON in raw text when parsed is None
    bad_json_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                parsed=None, text="{not-valid-json"
            )
        )
    )
    service_bad_json = LLMService(
        settings=Settings(GEMINI_API_KEY="test-key"), client=bad_json_client
    )
    with pytest.raises(LLMServiceError):
        service_bad_json.analyze_request("hi", [], None, "2026-12-15T10:00:00+05:00", "UTC")

    # Case 3: HTTP 502 surfaced cleanly by FastAPI when LLM fails
    client, engine = make_test_client(tmp_path, service_bad_json)
    try:
        with client:
            resp = client.post(
                "/chat",
                json={"user_id": "user_1", "message": "Schedule a meeting"},
            )
        assert resp.status_code == 502
    finally:
        engine.dispose()


def test_llm_service_parsed_and_json_fallback_paths():
    """LLMService accepts parsed Pydantic responses and valid raw JSON fallbacks."""
    expected = LLMStructuredResponse(
        operation_mode="new_task",
        actions=[
            LLMPlannedAction(
                order=1,
                action_type=ActionType.SEARCH_CONTACT,
                description="Find Usman",
            )
        ],
        merged_entities=ExtractedEntities(contact_name="Usman"),
    )

    parsed_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                parsed=expected, text=None
            )
        )
    )
    svc_parsed = LLMService(settings=Settings(GEMINI_API_KEY="test-key"), client=parsed_client)
    out1 = svc_parsed.analyze_request("Find Usman", [], None, "2026-12-15T10:00:00+05:00", "UTC")
    assert out1.merged_entities.contact_name == "Usman"

    json_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                parsed=None, text=expected.model_dump_json()
            )
        )
    )
    svc_json = LLMService(settings=Settings(GEMINI_API_KEY="test-key"), client=json_client)
    out2 = svc_json.analyze_request("Find Usman", [], None, "2026-12-15T10:00:00+05:00", "UTC")
    assert out2.actions[0].action_type == ActionType.SEARCH_CONTACT


def test_health_and_missing_conversation_endpoints(tmp_path):
    """Health endpoint returns ok and unknown conversation returns 404."""
    client, engine = make_test_client(tmp_path, StubLLMService({}))
    try:
        with client:
            health = client.get("/health")
            assert health.status_code == 200
            h_data = health.json()
            assert h_data["status"] == "ok"
            assert h_data["database_status"] == "connected"
            assert h_data["llm_provider"] == "gemini"

            missing = client.get("/conversations/does-not-exist")
            assert missing.status_code == 404
    finally:
        engine.dispose()


def test_relative_date_time_and_reminder_parser():
    """Date/time helpers resolve relative dates dynamically without inventing vague times."""
    ref = datetime(2026, 12, 15, 10, 0, tzinfo=ZoneInfo("Asia/Karachi"))  # Tuesday
    assert resolve_date("today", "Asia/Karachi", ref) == "2026-12-15"
    assert resolve_date("tomorrow", "Asia/Karachi", ref) == "2026-12-16"
    assert resolve_date("Monday", "Asia/Karachi", ref) == "2026-12-21"
    assert resolve_date("next Tuesday", "Asia/Karachi", ref) == "2026-12-22"

    assert normalize_time("2 PM") == "14:00"
    assert normalize_time("9:30 am") == "09:30"
    assert normalize_time("morning") is None  # Never invent exact clock time
    assert parse_reminder_minutes("one hour before") == 60
    assert parse_reminder_minutes("30 mins before") == 30
