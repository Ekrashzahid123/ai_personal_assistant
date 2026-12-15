"""CrewAI BaseTool implementations backed by user-isolated SQLite persistence."""

from datetime import datetime, timedelta
import json
import logging
import threading
from typing import Any, Optional, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field

from app.database.repository import AssistantRepository

logger = logging.getLogger(__name__)


class ToolExecutionFailedError(RuntimeError):
    """Raised when a tool execution fails (real or simulated failure)."""


class ToolAuditLog:
    """Thread-safe mutable container preserved across Pydantic model validation/copying."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def append(
        self,
        tool_name: str,
        payload: dict[str, Any],
        success: bool = True,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            self.events.append(
                {
                    "tool": tool_name,
                    "success": success,
                    "error": error,
                    "result": payload,
                }
            )


class SearchContactInput(BaseModel):
    """Input schema for searching contacts."""

    query: str = Field(..., description="Full or partial contact name to search for.")


class SaveContactInput(BaseModel):
    """Input schema for saving or updating a contact."""

    name: str = Field(..., description="Contact full name.")
    email: str = Field(default="", description="Contact email address.")
    department: str = Field(default="External", description="Company or department.")
    phone: str = Field(default="", description="Contact phone number.")


class CreateOrUpdateMeetingInput(BaseModel):
    """Input schema for creating or updating a calendar meeting."""

    title: str = Field(..., description="Meeting title or topic.")
    meeting_date: str = Field(..., description="Meeting date in YYYY-MM-DD format.")
    meeting_time: str = Field(..., description="Start time in 24-hour HH:MM format.")
    duration_minutes: int = Field(
        default=30, description="Meeting duration in minutes."
    )
    participants: list[str] = Field(
        default_factory=list, description="List of participant names."
    )
    is_internal: Optional[bool] = Field(
        default=None, description="Whether the meeting is internal."
    )


class CreateReminderInput(BaseModel):
    """Input schema for creating or updating a task/reminder."""

    description: str = Field(..., description="Reminder description.")
    remind_at_date: Optional[str] = Field(
        default=None, description="Reminder date in YYYY-MM-DD format."
    )
    remind_at_time: Optional[str] = Field(
        default=None, description="Reminder time in 24-hour HH:MM format."
    )
    minutes_before: Optional[int] = Field(
        default=None, description="Minutes before the related meeting to remind."
    )
    meeting_time: Optional[str] = Field(
        default=None,
        description="Related meeting time in 24-hour HH:MM format if minutes_before is used.",
    )


class DraftEmailInput(BaseModel):
    """Input schema for creating or updating an email draft (never sent)."""

    recipient_name: str = Field(..., description="Recipient's name.")
    recipient_email: Optional[str] = Field(
        default=None, description="Recipient email address if known."
    )
    subject: str = Field(..., description="Email subject line.")
    body: str = Field(..., description="Email body text.")


class _UserScopedBaseTool(BaseTool):
    """Base class binding user_id, task_id, repository, and audit log in Python."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    repository: Any = Field(exclude=True)
    user_id: str = Field(exclude=True)
    task_id: str = Field(default="", exclude=True)
    audit_log: ToolAuditLog = Field(default_factory=ToolAuditLog, exclude=True)
    fail_on_tools: set[str] = Field(default_factory=set, exclude=True)

    def _guard_simulated_failure(self) -> None:
        if self.name in self.fail_on_tools:
            err = f"Simulated failure in tool '{self.name}'."
            self.audit_log.append(
                self.name,
                {"tool": self.name, "failed": True, "error": err},
                success=False,
                error=err,
            )
            raise ToolExecutionFailedError(err)

    def _record_event(self, tool_name: str, payload: dict[str, Any]) -> str:
        self.audit_log.append(tool_name, payload, success=True)
        return json.dumps(payload, default=str)


class SearchContactTool(_UserScopedBaseTool):
    """Search synthetic contacts strictly within the authenticated user's directory."""

    name: str = "search_contact"
    description: str = (
        "Search the user's contact directory by full or partial name. "
        "Returns matching contact records including name, email, department, and phone."
    )
    args_schema: Type[BaseModel] = SearchContactInput

    def _run(self, query: str) -> str:
        self._guard_simulated_failure()
        repo: AssistantRepository = self.repository
        matches = repo.search_contacts(user_id=self.user_id, query=query)
        payload = {
            "tool": self.name,
            "query": query,
            "count": len(matches),
            "matches": matches,
        }
        return self._record_event(self.name, payload)


class SaveContactTool(_UserScopedBaseTool):
    """Create or update a contact strictly within the authenticated user's directory."""

    name: str = "save_contact"
    description: str = (
        "Save a new contact or update an existing contact in the user's directory."
    )
    args_schema: Type[BaseModel] = SaveContactInput

    def _run(
        self,
        name: str,
        email: str = "",
        department: str = "External",
        phone: str = "",
    ) -> str:
        self._guard_simulated_failure()
        repo: AssistantRepository = self.repository
        saved = repo.create_or_update_contact(
            user_id=self.user_id,
            name=name,
            email=email,
            department=department,
            phone=phone,
        )
        payload = {
            "tool": self.name,
            "saved_contact": saved,
            "note": "Contact saved to the user's isolated SQLite directory.",
        }
        return self._record_event(self.name, payload)


class CreateOrUpdateMeetingTool(_UserScopedBaseTool):
    """Create or update a simulated calendar meeting for the authenticated user."""

    name: str = "create_or_update_meeting"
    description: str = (
        "Create a new simulated calendar meeting or update an existing meeting in SQLite. "
        "Requires explicit user approval before invocation."
    )
    args_schema: Type[BaseModel] = CreateOrUpdateMeetingInput

    def _run(
        self,
        title: str,
        meeting_date: str,
        meeting_time: str,
        duration_minutes: int = 30,
        participants: Optional[list[str]] = None,
        is_internal: Optional[bool] = None,
    ) -> str:
        self._guard_simulated_failure()
        repo: AssistantRepository = self.repository
        meeting = repo.upsert_meeting(
            user_id=self.user_id,
            task_id=self.task_id or f"meeting-{meeting_date}-{meeting_time}",
            title=title,
            meeting_date=meeting_date,
            meeting_time=meeting_time,
            duration_minutes=duration_minutes,
            participants=participants or [],
            is_internal=is_internal,
        )
        payload = {
            "tool": self.name,
            "simulated": True,
            "meeting": meeting,
            "note": "Simulated meeting persisted to SQLite calendar store.",
        }
        return self._record_event(self.name, payload)


class CreateReminderTool(_UserScopedBaseTool):
    """Create or update a simulated task or reminder for the authenticated user."""

    name: str = "create_reminder"
    description: str = (
        "Create or update a simulated reminder in SQLite, optionally computed as an offset "
        "before a meeting time."
    )
    args_schema: Type[BaseModel] = CreateReminderInput

    def _run(
        self,
        description: str,
        remind_at_date: Optional[str] = None,
        remind_at_time: Optional[str] = None,
        minutes_before: Optional[int] = None,
        meeting_time: Optional[str] = None,
    ) -> str:
        self._guard_simulated_failure()
        computed_time = remind_at_time
        if computed_time is None and meeting_time and minutes_before is not None:
            try:
                base_dt = datetime.strptime(meeting_time.strip(), "%H:%M")
                computed_time = (base_dt - timedelta(minutes=minutes_before)).strftime(
                    "%H:%M"
                )
            except ValueError:
                computed_time = None

        repo: AssistantRepository = self.repository
        reminder = repo.create_or_update_reminder(
            user_id=self.user_id,
            task_id=self.task_id or f"reminder-{description[:24]}",
            description=description,
            remind_at_date=remind_at_date,
            remind_at_time=computed_time,
            minutes_before=minutes_before,
        )
        payload = {
            "tool": self.name,
            "simulated": True,
            "reminder": reminder,
            "note": "Simulated reminder persisted to SQLite.",
        }
        return self._record_event(self.name, payload)


class DraftEmailTool(_UserScopedBaseTool):
    """Create or update an email draft in SQLite (stored strictly as 'draft', never sent)."""

    name: str = "draft_email"
    description: str = (
        "Draft an email and store it in the user's SQLite drafts folder with status='draft'. "
        "This tool NEVER sends an email."
    )
    args_schema: Type[BaseModel] = DraftEmailInput

    def _run(
        self,
        recipient_name: str,
        subject: str,
        body: str,
        recipient_email: Optional[str] = None,
    ) -> str:
        self._guard_simulated_failure()
        repo: AssistantRepository = self.repository
        resolved_email = recipient_email
        if not resolved_email and recipient_name:
            matches = repo.search_contacts(user_id=self.user_id, query=recipient_name)
            if len(matches) == 1:
                resolved_email = matches[0]["email"]
            elif matches:
                exact = [
                    m for m in matches if m["name"].lower() == recipient_name.lower()
                ]
                if exact:
                    resolved_email = exact[0]["email"]

        draft = repo.create_or_update_email_draft(
            user_id=self.user_id,
            task_id=self.task_id or f"draft-{recipient_name[:24]}",
            recipient_name=recipient_name,
            recipient_email=resolved_email,
            subject=subject,
            body=body,
        )
        payload = {
            "tool": self.name,
            "simulated": True,
            "sent": False,
            "draft": draft,
            "note": "Email saved as status='draft' in SQLite; message was NOT sent.",
        }
        return self._record_event(self.name, payload)


def build_user_scoped_tools(
    repository: AssistantRepository,
    user_id: str,
    task_id: str,
    audit_log: ToolAuditLog,
    fail_on_tools: Optional[set[str]] = None,
) -> dict[str, _UserScopedBaseTool]:
    """Instantiate all user-scoped CrewAI tools sharing a single audit log."""
    shared = {
        "repository": repository,
        "user_id": user_id,
        "task_id": task_id,
        "audit_log": audit_log,
        "fail_on_tools": set(fail_on_tools or ()),
    }
    return {
        "search_contact": SearchContactTool(**shared),
        "save_contact": SaveContactTool(**shared),
        "create_or_update_meeting": CreateOrUpdateMeetingTool(**shared),
        "create_reminder": CreateReminderTool(**shared),
        "draft_email": DraftEmailTool(**shared),
    }
