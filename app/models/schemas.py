"""Pydantic models for API contracts, internal state, and structured LLM output."""

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class ActionType(str, Enum):
    """Supported assistant action types."""

    SCHEDULE_MEETING = "schedule_meeting"
    UPDATE_MEETING = "update_meeting"
    SEARCH_CONTACT = "search_contact"
    SAVE_CONTACT = "save_contact"
    DRAFT_EMAIL = "draft_email"
    CREATE_REMINDER = "create_reminder"
    SAVE_PREFERENCE = "save_preference"
    REMOVE_PREFERENCE = "remove_preference"
    VIEW_PREFERENCES = "view_preferences"
    CONFIRM_TASK = "confirm_task"
    CANCEL_TASK = "cancel_task"
    CLARIFY = "clarify"


class ActionStatus(str, Enum):
    """Lifecycle status for an individual planned action."""

    IDENTIFIED = "identified"
    MISSING_INFO = "missing_info"
    NEEDS_CLARIFICATION = "needs_clarification"
    PLANNED = "planned"
    SIMULATED_EXECUTED = "simulated_executed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskStatus(str, Enum):
    """Overall status for the active task in a conversation."""

    AWAITING_INFO = "awaiting_info"
    AWAITING_CLARIFICATION = "awaiting_clarification"
    READY_FOR_CONFIRMATION = "ready_for_confirmation"
    PARTIAL_FAILURE = "partial_failure"
    SIMULATED_COMPLETED = "simulated_completed"
    CANCELLED = "cancelled"


class ExtractedEntities(BaseModel):
    """Structured entities extracted from natural-language requests."""

    contact_name: Optional[str] = None
    contact_email: Optional[str] = None
    contact_phone: Optional[str] = None
    contact_company: Optional[str] = None
    contact_title: Optional[str] = None
    meeting_title: Optional[str] = None
    meeting_date_raw: Optional[str] = None
    meeting_date: Optional[str] = None  # Resolved ISO date: YYYY-MM-DD
    meeting_time_raw: Optional[str] = None
    meeting_time: Optional[str] = None  # Normalized 24-hour time: HH:MM
    meeting_duration_minutes: Optional[int] = None
    participants: list[str] = Field(default_factory=list)
    is_internal_meeting: Optional[bool] = None
    reminder_time_raw: Optional[str] = None
    reminder_minutes_before: Optional[int] = None
    email_requirements: Optional[str] = None

    @field_validator("meeting_duration_minutes")
    @classmethod
    def validate_duration(cls, value: Optional[int]) -> Optional[int]:
        """Ensure meeting duration is between 1 and 1440 minutes when provided."""
        if value is not None and not (1 <= value <= 1440):
            raise ValueError("meeting_duration_minutes must be between 1 and 1440.")
        return value

    @field_validator("reminder_minutes_before")
    @classmethod
    def validate_reminder_minutes(cls, value: Optional[int]) -> Optional[int]:
        """Ensure reminder offset is between 0 and 10080 minutes when provided."""
        if value is not None and not (0 <= value <= 10080):
            raise ValueError("reminder_minutes_before must be between 0 and 10080.")
        return value


class LLMPlannedAction(BaseModel):
    """Single action identified by the LLM in execution order."""

    order: int
    action_type: ActionType
    description: str
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    depends_on_order: Optional[int] = None

    @field_validator("order", "depends_on_order")
    @classmethod
    def validate_positive_order(cls, value: Optional[int]) -> Optional[int]:
        """Ensure action order indices are positive integers."""
        if value is not None and value < 1:
            raise ValueError("Action order must be >= 1.")
        return value

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        """Ensure action description is non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Action description cannot be empty.")
        return cleaned


class PreferenceOperation(BaseModel):
    """Structured user preference mutation extracted by the LLM (Feature 3)."""

    op: Literal["set", "remove"]
    key: str
    value: Optional[str] = None
    category: str = "general"
    source_text: Optional[str] = None


class ExtractedBusinessCard(BaseModel):
    """Structured contact data extracted from a business card image (Feature 4)."""

    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    company: Optional[str] = None
    title: Optional[str] = None
    uncertain_fields: list[str] = Field(default_factory=list)
    raw_notes: Optional[str] = None


class LLMStructuredResponse(BaseModel):
    """Strict schema enforced on the Gemini LLM structured output."""

    is_follow_up: bool = False
    operation_mode: Literal[
        "new_task",
        "update_existing",
        "confirm_existing",
        "cancel_existing",
        "interruption_query",
        "unclear",
    ] = "new_task"
    actions: list[LLMPlannedAction] = Field(default_factory=list)
    merged_entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    preference_operations: list[PreferenceOperation] = Field(default_factory=list)
    is_internal_meeting: Optional[bool] = None
    participants_to_add: list[str] = Field(default_factory=list)
    participants_to_remove: list[str] = Field(default_factory=list)
    ambiguous_references: list[str] = Field(default_factory=list)
    llm_clarification_question: Optional[str] = None
    reasoning_summary: str = ""


class PlannedAction(BaseModel):
    """Validated action returned to the client and stored in task state."""

    order: int
    action_type: ActionType
    status: ActionStatus
    description: str
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    missing_fields: list[str] = Field(default_factory=list)
    ambiguous_fields: list[str] = Field(default_factory=list)
    simulated_result: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class PendingTaskState(BaseModel):
    """Persisted state for the current pending task in a conversation."""

    task_id: str
    status: TaskStatus
    actions: list[PlannedAction] = Field(default_factory=list)
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    missing_fields: list[str] = Field(default_factory=list)
    ambiguous_contacts: dict[str, list[dict[str, str]]] = Field(default_factory=dict)
    extracted_card: Optional[ExtractedBusinessCard] = None
    uncertain_card_fields: list[str] = Field(default_factory=list)
    duplicate_contacts: list[dict[str, str]] = Field(default_factory=list)


class ChatRequest(BaseModel):
    """Incoming request payload for POST /chat."""

    user_id: str = Field(..., min_length=1, max_length=100)
    conversation_id: Optional[str] = Field(default=None, max_length=100)
    message: str = Field(..., min_length=1, max_length=4000)
    timezone: Optional[str] = Field(default=None, max_length=64)
    simulate_failure_tool: Optional[
        Literal[
            "search_contact",
            "save_contact",
            "create_or_update_meeting",
            "draft_email",
            "create_reminder",
        ]
    ] = None

    @field_validator("user_id", "message")
    @classmethod
    def strip_and_reject_blank(cls, value: str) -> str:
        """Ensure required text fields are not blank whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned

    @field_validator("conversation_id", "timezone")
    @classmethod
    def normalize_optional_str(cls, value: Optional[str]) -> Optional[str]:
        """Convert blank optional strings to None."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ChatResponse(BaseModel):
    """Structured response payload returned by POST /chat and POST /chat/upload."""

    conversation_id: str
    user_id: str
    assistant_message: str
    is_follow_up: bool
    task_status: Optional[TaskStatus] = None
    actions: list[PlannedAction] = Field(default_factory=list)
    extracted_entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    missing_information: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    ambiguous_contacts: dict[str, list[dict[str, str]]] = Field(default_factory=dict)
    extracted_card: Optional[ExtractedBusinessCard] = None
    uncertain_card_fields: list[str] = Field(default_factory=list)
    duplicate_contacts: list[dict[str, str]] = Field(default_factory=list)
    applied_preferences: dict[str, str] = Field(default_factory=dict)
    preference_conflicts: list[str] = Field(default_factory=list)
    execution_note: str


class PreferenceRecord(BaseModel):
    """Serialized persistent user preference."""

    preference_key: str
    preference_value: str
    category: str
    source_text: Optional[str] = None
    updated_at: datetime


class PreferencesListResponse(BaseModel):
    """Response payload for GET /preferences."""

    user_id: str
    preferences: list[PreferenceRecord] = Field(default_factory=list)


class MessageRecord(BaseModel):
    """Serialized conversation message for history retrieval."""

    id: int
    role: Literal["user", "assistant"]
    content: str
    metadata: Optional[dict[str, Any]] = None
    created_at: datetime


class ConversationHistoryResponse(BaseModel):
    """Response payload for GET /conversations/{conversation_id}."""

    conversation_id: str
    user_id: str
    created_at: datetime
    updated_at: datetime
    pending_task: Optional[PendingTaskState] = None
    messages: list[MessageRecord] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    app_name: str
    version: str
    database_status: str
    llm_provider: str
    llm_configured: bool


class ContactRecord(BaseModel):
    """Serialized contact record scoped to a user."""

    name: str
    email: str
    department: str
    phone: str


class MeetingRecord(BaseModel):
    """Serialized simulated meeting record scoped to a user."""

    id: int
    task_id: str
    title: str
    meeting_date: str
    meeting_time: str
    duration_minutes: int
    participants: list[str] = Field(default_factory=list)
    is_internal: Optional[bool] = None
    status: str
    created_at: datetime
    updated_at: datetime


class ReminderRecord(BaseModel):
    """Serialized simulated reminder record scoped to a user."""

    id: int
    task_id: str
    description: str
    remind_at_date: Optional[str] = None
    remind_at_time: Optional[str] = None
    minutes_before: Optional[int] = None
    status: str
    created_at: datetime
    updated_at: datetime


class EmailDraftRecord(BaseModel):
    """Serialized simulated email draft record (status='draft', never sent)."""

    id: int
    task_id: str
    recipient_name: str
    recipient_email: Optional[str] = None
    subject: str
    body: str
    status: Literal["draft"] = "draft"
    created_at: datetime
    updated_at: datetime


class WorkspaceResponse(BaseModel):
    """Observable persisted application state produced by CrewAI tools for a user."""

    user_id: str
    contacts: list[ContactRecord] = Field(default_factory=list)
    meetings: list[MeetingRecord] = Field(default_factory=list)
    reminders: list[ReminderRecord] = Field(default_factory=list)
    email_drafts: list[EmailDraftRecord] = Field(default_factory=list)
