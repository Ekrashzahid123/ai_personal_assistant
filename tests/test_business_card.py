"""Pytest suite for Feature 4: Image-to-Action Business Card Extraction & Validation."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.config import Settings
from app.database.connection import create_db_engine
from app.main import create_app
from app.models.schemas import (
    ActionStatus,
    ActionType,
    ExtractedBusinessCard,
    ExtractedEntities,
    LLMPlannedAction,
    LLMStructuredResponse,
    TaskStatus,
)
from app.services.llm_service import LLMService


class CardStubLLM(LLMService):
    """Stub LLM simulating multimodal card extraction + follow-up chaining."""

    def __init__(self, card_to_return: ExtractedBusinessCard) -> None:
        super().__init__(settings=Settings(GEMINI_API_KEY="test-key"))
        self.card_to_return = card_to_return

    def extract_business_card(
        self,
        image_bytes: bytes,
        mime_type: str,
        user_instruction: str = "",
    ) -> ExtractedBusinessCard:
        return self.card_to_return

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

        if "save this contact" in text:
            return LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SAVE_CONTACT,
                        description="Save extracted contact",
                    ),
                    LLMPlannedAction(
                        order=2,
                        action_type=ActionType.DRAFT_EMAIL,
                        description="Draft a follow-up message",
                        depends_on_order=1,
                    ),
                    LLMPlannedAction(
                        order=3,
                        action_type=ActionType.CREATE_REMINDER,
                        description="Remind me to contact this person next week",
                        depends_on_order=1,
                    ),
                ],
                merged_entities=ExtractedEntities(
                    reminder_time_raw="next week",
                    email_requirements="Follow-up message after meeting",
                ),
            )

        if "nadia@acme.test" in text:
            return LLMStructuredResponse(
                is_follow_up=True,
                operation_mode="update_existing",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SAVE_CONTACT,
                        description="Update extracted contact details",
                    )
                ],
                merged_entities=ExtractedEntities(
                    contact_email="nadia@acme.test",
                    contact_phone="+92-300-9998888",
                ),
            )

        if "yes" in text or "confirm" in text:
            return LLMStructuredResponse(
                is_follow_up=True,
                operation_mode="confirm_existing",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.CONFIRM_TASK,
                        description="Confirm actions",
                    )
                ],
            )

        if "find nadia" in text:
            return LLMStructuredResponse(
                operation_mode="new_task",
                actions=[
                    LLMPlannedAction(
                        order=1,
                        action_type=ActionType.SEARCH_CONTACT,
                        description="Search Nadia contact",
                    )
                ],
                merged_entities=ExtractedEntities(contact_name="Nadia"),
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


def build_card_app(tmp_path, db_name: str, llm_service: LLMService):
    db_url = f"sqlite:///{tmp_path / db_name}"
    settings = Settings(
        DATABASE_URL=db_url,
        GEMINI_API_KEY="test-key",
        DEFAULT_TIMEZONE="Asia/Karachi",
    )
    engine = create_db_engine(db_url)
    return create_app(
        settings=settings,
        engine_override=engine,
        llm_service_override=llm_service,
    ), engine


def test_business_card_upload_chains_actions_and_persists_contact(tmp_path):
    """Valid card upload plans save_contact -> draft_email -> create_reminder and saves on confirm."""
    card = ExtractedBusinessCard(
        name="Nadia Farooq",
        email="nadia.farooq@acme.test",
        phone="+92-300-5551234",
        company="Acme Corp",
        title="VP Engineering",
    )
    app, engine = build_card_app(tmp_path, "card_ok.db", CardStubLLM(card))

    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/chat/upload",
                data={
                    "user_id": "user_1",
                    "conversation_id": "card-conv-1",
                    "message": "Save this contact, draft a follow-up message and remind me to contact this person next week.",
                },
                files={"file": ("card.png", b"\x89PNG\r\n\x1a\nfake-bytes", "image/png")},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["task_status"] == TaskStatus.READY_FOR_CONFIRMATION.value
            assert [a["action_type"] for a in d1["actions"]] == [
                "save_contact",
                "draft_email",
                "create_reminder",
            ]
            assert d1["extracted_card"]["name"] == "Nadia Farooq"
            assert d1["uncertain_card_fields"] == []
            assert d1["duplicate_contacts"] == []

            # Confirm execution -> saves Nadia into user_1's synthetic contacts
            r2 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "card-conv-1",
                    "message": "Yes, confirm.",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["task_status"] == TaskStatus.SIMULATED_COMPLETED.value
            assert all(a["status"] == ActionStatus.SIMULATED_EXECUTED.value for a in d2["actions"])

            # Verify Nadia is now searchable for user_1
            r3 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "card-conv-2",
                    "message": "Find Nadia's contact.",
                },
            )
            assert r3.status_code == 200
            assert "Nadia Farooq" in r3.json()["assistant_message"]

            # User isolation: user_2 must NOT see Nadia saved by user_1
            r4 = client.post(
                "/chat",
                json={
                    "user_id": "user_2",
                    "conversation_id": "card-conv-u2",
                    "message": "Find Nadia's contact.",
                },
            )
            assert r4.status_code == 200
            assert "No contact found" in r4.json()["assistant_message"]
    finally:
        engine.dispose()


def test_uncertain_card_fields_block_save_until_corrected(tmp_path):
    """Malformed/uncertain card fields trigger clarification and resolve cleanly on follow-up."""
    card = ExtractedBusinessCard(
        name="Nadia Farooq",
        email="bad-email-ocr",
        phone="123",
        company="Acme Corp",
        uncertain_fields=["email"],
    )
    app, engine = build_card_app(tmp_path, "card_uncertain.db", CardStubLLM(card))

    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/chat/upload",
                data={
                    "user_id": "user_1",
                    "conversation_id": "card-unc-1",
                    "message": "Save this contact, draft a follow-up message and remind me to contact this person next week.",
                },
                files={"file": ("blurry.jpg", b"fake-jpeg", "image/jpeg")},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["task_status"] == TaskStatus.AWAITING_CLARIFICATION.value
            assert set(d1["uncertain_card_fields"]) == {"email", "phone"}
            assert d1["actions"][0]["status"] == ActionStatus.NEEDS_CLARIFICATION.value

            # User corrects email and phone in follow-up
            r2 = client.post(
                "/chat",
                json={
                    "user_id": "user_1",
                    "conversation_id": "card-unc-1",
                    "message": "The email is nadia@acme.test and phone is +92-300-9998888.",
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["uncertain_card_fields"] == []
            assert d2["extracted_card"]["email"] == "nadia@acme.test"
            assert d2["task_status"] == TaskStatus.READY_FOR_CONFIRMATION.value
    finally:
        engine.dispose()


def test_duplicate_card_detection_and_invalid_upload(tmp_path):
    """Duplicate contacts are flagged and non-image uploads are rejected."""
    duplicate_card = ExtractedBusinessCard(
        name="Ahmed Khan",
        email="ahmed.khan@axiscyber.test",
        phone="+92-300-1110001",
        company="Axis Cyber",
    )
    app, engine = build_card_app(tmp_path, "card_dup.db", CardStubLLM(duplicate_card))

    try:
        with TestClient(app) as client:
            r_dup = client.post(
                "/chat/upload",
                data={
                    "user_id": "user_1",
                    "conversation_id": "card-dup-1",
                    "message": "Save this contact.",
                },
                files={"file": ("card.png", b"fake-png", "image/png")},
            )
            assert r_dup.status_code == 200
            dd = r_dup.json()
            assert dd["task_status"] == TaskStatus.AWAITING_CLARIFICATION.value
            assert len(dd["duplicate_contacts"]) == 1
            assert dd["duplicate_contacts"][0]["email"] == "ahmed.khan@axiscyber.test"

            # Non-image file type must be rejected with 400
            bad_upload = client.post(
                "/chat/upload",
                data={"user_id": "user_1", "message": "Save this contact."},
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            assert bad_upload.status_code == 400
    finally:
        engine.dispose()


def test_extract_business_card_untrusted_prompt_guard():
    """LLMService.extract_business_card validates ExtractedBusinessCard and passes security prompt."""
    captured_configs = []
    expected_card = ExtractedBusinessCard(
        name="Zara Tariq",
        email="zara@example.test",
        phone="+92-300-7778888",
        uncertain_fields=[],
    )

    def fake_generate_content(**kwargs):
        captured_configs.append(kwargs["config"])
        return SimpleNamespace(parsed=expected_card, text=None)

    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=fake_generate_content)
    )
    svc = LLMService(settings=Settings(GEMINI_API_KEY="test-key"), client=fake_client)
    card = svc.extract_business_card(b"fake-bytes", "image/png", "Save this contact")

    assert card.name == "Zara Tariq"
    assert "untrusted data" in captured_configs[0].system_instruction.lower()
