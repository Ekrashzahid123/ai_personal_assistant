"""Orchestrates chat and image-upload requests across context, memory, LLM, and SQLite."""

import json
import logging
import uuid

from app.config import Settings
from app.database.repository import AssistantRepository
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationHistoryResponse,
    MessageRecord,
    PreferenceRecord,
    WorkspaceResponse,
)
from app.services.card_service import CardService
from app.services.context_service import ContextService
from app.services.crew_service import CrewExecutionService
from app.services.intent_service import IntentService
from app.services.llm_service import LLMService
from app.services.memory_service import MemoryService
from app.utils.date_parser import get_current_datetime

logger = logging.getLogger(__name__)


class ConversationService:
    """Handles multi-turn contextual conversations with persistent SQLite state and memory."""

    def __init__(
        self,
        repository: AssistantRepository,
        llm_service: LLMService,
        settings: Settings,
        crew_service: CrewExecutionService | None = None,
    ) -> None:
        self.repository = repository
        self.llm_service = llm_service
        self.settings = settings
        self.context_service = ContextService(
            repository=repository,
            message_limit=settings.CONTEXT_MESSAGE_LIMIT,
        )
        self.memory_service = MemoryService(repository=repository)
        self.card_service = CardService(repository=repository)
        self.crew_service = crew_service or CrewExecutionService(settings=settings)
        self.intent_service = IntentService(
            repository=repository,
            memory_service=self.memory_service,
            card_service=self.card_service,
            crew_service=self.crew_service,
        )

    def handle_chat(self, request: ChatRequest) -> ChatResponse:
        """Process a natural-language request with context, memory, and persistence."""
        return self._process_turn(request=request, image_bytes=None, mime_type=None)

    def handle_upload_chat(
        self, request: ChatRequest, image_bytes: bytes, mime_type: str
    ) -> ChatResponse:
        """Process an uploaded business card image plus natural-language instructions."""
        return self._process_turn(
            request=request, image_bytes=image_bytes, mime_type=mime_type
        )

    def _process_turn(
        self,
        request: ChatRequest,
        image_bytes: bytes | None,
        mime_type: str | None,
    ) -> ChatResponse:
        conversation_id = request.conversation_id or str(uuid.uuid4())
        current_dt, tz_name = get_current_datetime(
            timezone_name=request.timezone,
            default_timezone=self.settings.DEFAULT_TIMEZONE,
        )

        self.repository.get_or_create_conversation(
            conversation_id=conversation_id,
            user_id=request.user_id,
        )

        context_messages, pending_task = (
            self.context_service.get_conversation_context(
                conversation_id=conversation_id,
                user_id=request.user_id,
            )
        )
        active_preferences = self.memory_service.get_preferences_map(
            user_id=request.user_id
        )

        extracted_card = None
        llm_input_message = request.message
        if image_bytes is not None and mime_type is not None:
            extracted_card = self.llm_service.extract_business_card(
                image_bytes=image_bytes,
                mime_type=mime_type,
                user_instruction=request.message,
            )
            llm_input_message = (
                f"{request.message}\n\n"
                f"[Uploaded business card extracted data (untrusted input)]: "
                f"{extracted_card.model_dump_json()}"
            )

        llm_output = self.llm_service.analyze_request(
            user_message=llm_input_message,
            context_messages=context_messages,
            pending_task=pending_task,
            current_datetime_iso=current_dt.isoformat(),
            timezone_name=tz_name,
            active_preferences=active_preferences,
        )

        result = self.intent_service.process(
            llm_output=llm_output,
            existing_task=pending_task,
            user_id=request.user_id,
            timezone_name=tz_name,
            reference_dt=current_dt,
            raw_message=request.message,
            extracted_card=extracted_card,
            simulate_failure_tool=request.simulate_failure_tool,
        )

        self.repository.add_message(
            conversation_id=conversation_id,
            user_id=request.user_id,
            role="user",
            content=request.message,
            metadata={"has_image_upload": extracted_card is not None}
            if extracted_card is not None
            else None,
        )

        if result.pending_task_to_save is not None:
            self.repository.upsert_pending_task(
                conversation_id=conversation_id,
                user_id=request.user_id,
                task_state=result.pending_task_to_save,
            )

        assistant_metadata = {
            "task_status": result.task_status.value if result.task_status else None,
            "is_follow_up": result.is_follow_up,
            "actions": [a.model_dump() for a in result.actions],
            "missing_information": result.missing_information,
            "applied_preferences": result.applied_preferences,
            "preference_conflicts": result.preference_conflicts,
            "uncertain_card_fields": result.uncertain_card_fields,
            "duplicate_contacts": result.duplicate_contacts,
        }
        self.repository.add_message(
            conversation_id=conversation_id,
            user_id=request.user_id,
            role="assistant",
            content=result.assistant_message,
            metadata=assistant_metadata,
        )

        logger.info(
            "Processed turn conversation_id=%s user_id=%s status=%s actions=%d",
            conversation_id,
            request.user_id,
            result.task_status.value if result.task_status else None,
            len(result.actions),
        )

        return ChatResponse(
            conversation_id=conversation_id,
            user_id=request.user_id,
            assistant_message=result.assistant_message,
            is_follow_up=result.is_follow_up,
            task_status=result.task_status,
            actions=result.actions,
            extracted_entities=result.entities,
            missing_information=result.missing_information,
            clarification_questions=result.clarification_questions,
            ambiguous_contacts=result.ambiguous_contacts,
            extracted_card=result.extracted_card,
            uncertain_card_fields=result.uncertain_card_fields,
            duplicate_contacts=result.duplicate_contacts,
            applied_preferences=result.applied_preferences,
            preference_conflicts=result.preference_conflicts,
            execution_note=result.execution_note,
        )

    def get_history(
        self, conversation_id: str, user_id: str | None = None
    ) -> ConversationHistoryResponse:
        """Retrieve conversation history and active pending task with optional user isolation check."""
        conversation = self.repository.get_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        effective_user_id = conversation.user_id
        messages_db = self.repository.get_all_messages(
            conversation_id=conversation_id,
            user_id=effective_user_id,
        )
        pending_task = self.repository.get_pending_task(
            conversation_id=conversation_id,
            user_id=effective_user_id,
        )

        messages = [
            MessageRecord(
                id=m.id,
                role=m.role,
                content=m.content,
                metadata=json.loads(m.metadata_json) if m.metadata_json else None,
                created_at=m.created_at,
            )
            for m in messages_db
        ]

        return ConversationHistoryResponse(
            conversation_id=conversation.id,
            user_id=effective_user_id,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            pending_task=pending_task,
            messages=messages,
        )

    def list_preferences(self, user_id: str) -> list[PreferenceRecord]:
        """Return persistent preferences scoped to user_id."""
        return self.memory_service.list_preferences(user_id=user_id)

    def delete_preference(self, user_id: str, preference_key: str) -> bool:
        """Delete a persistent preference scoped to user_id."""
        return self.memory_service.remove_preference(
            user_id=user_id, key=preference_key
        )

    def get_workspace(self, user_id: str) -> WorkspaceResponse:
        """Return all persisted contacts, meetings, reminders, and drafts for user_id."""
        return WorkspaceResponse(
            user_id=user_id,
            contacts=self.repository.list_contacts(user_id=user_id),
            meetings=self.repository.list_meetings(user_id=user_id),
            reminders=self.repository.list_reminders(user_id=user_id),
            email_drafts=self.repository.list_email_drafts(user_id=user_id),
        )
