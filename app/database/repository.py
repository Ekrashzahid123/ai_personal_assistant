"""Data access repository with strict user and conversation isolation."""

import json
import logging
import threading
from typing import Any, Optional
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.database.models import (
    ConversationDB,
    EmailDraftDB,
    MeetingDB,
    MessageDB,
    PendingTaskDB,
    ReminderDB,
    SyntheticContactDB,
    UserPreferenceDB,
    utc_now,
)
from app.models.schemas import PendingTaskState

logger = logging.getLogger(__name__)


class ConversationNotFoundError(Exception):
    """Raised when a requested conversation does not exist."""


class UnauthorizedConversationAccessError(Exception):
    """Raised when a user attempts to access another user's conversation."""


class AssistantRepository:
    """Encapsulates all SQLite/PostgreSQL persistence operations."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self._lock = threading.RLock()

    def get_or_create_conversation(
        self, conversation_id: str, user_id: str
    ) -> ConversationDB:
        """Fetch a conversation verifying user ownership, or create it if new."""
        conversation = (
            self.db.query(ConversationDB)
            .filter(ConversationDB.id == conversation_id)
            .first()
        )
        if conversation is not None:
            if conversation.user_id != user_id:
                logger.warning(
                    "User isolation violation blocked: user=%s attempted access to conversation=%s owned by=%s",
                    user_id,
                    conversation_id,
                    conversation.user_id,
                )
                raise UnauthorizedConversationAccessError(
                    "You do not have permission to access this conversation."
                )
            return conversation

        conversation = ConversationDB(id=conversation_id, user_id=user_id)
        self.db.add(conversation)
        self.db.commit()
        self.db.refresh(conversation)
        logger.info(
            "Created conversation_id=%s for user_id=%s", conversation_id, user_id
        )
        return conversation

    def get_conversation(
        self, conversation_id: str, user_id: Optional[str] = None
    ) -> ConversationDB:
        """Retrieve a conversation by ID and enforce user isolation when user_id is given."""
        conversation = (
            self.db.query(ConversationDB)
            .filter(ConversationDB.id == conversation_id)
            .first()
        )
        if conversation is None:
            raise ConversationNotFoundError(
                f"Conversation '{conversation_id}' was not found."
            )
        if user_id is not None and conversation.user_id != user_id:
            logger.warning(
                "User isolation violation on read: user=%s conversation=%s owner=%s",
                user_id,
                conversation_id,
                conversation.user_id,
            )
            raise UnauthorizedConversationAccessError(
                "You do not have permission to access this conversation."
            )
        return conversation

    def add_message(
        self,
        conversation_id: str,
        user_id: str,
        role: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> MessageDB:
        """Persist a chat message and update conversation timestamp."""
        metadata_json = json.dumps(metadata, default=str) if metadata is not None else None
        msg = MessageDB(
            conversation_id=conversation_id,
            user_id=user_id,
            role=role,
            content=content,
            metadata_json=metadata_json,
        )
        self.db.add(msg)

        conversation = (
            self.db.query(ConversationDB)
            .filter(
                ConversationDB.id == conversation_id,
                ConversationDB.user_id == user_id,
            )
            .first()
        )
        if conversation is not None:
            conversation.updated_at = utc_now()

        self.db.commit()
        self.db.refresh(msg)
        return msg

    def get_recent_messages(
        self, conversation_id: str, user_id: str, limit: int = 10
    ) -> list[MessageDB]:
        """Return the most recent messages for a user's conversation in chronological order."""
        rows = (
            self.db.query(MessageDB)
            .filter(
                MessageDB.conversation_id == conversation_id,
                MessageDB.user_id == user_id,
            )
            .order_by(MessageDB.id.desc())
            .limit(limit)
            .all()
        )
        return list(reversed(rows))

    def get_all_messages(self, conversation_id: str, user_id: str) -> list[MessageDB]:
        """Return all messages for a user's conversation in chronological order."""
        return (
            self.db.query(MessageDB)
            .filter(
                MessageDB.conversation_id == conversation_id,
                MessageDB.user_id == user_id,
            )
            .order_by(MessageDB.id.asc())
            .all()
        )

    def get_pending_task(
        self, conversation_id: str, user_id: str
    ) -> Optional[PendingTaskState]:
        """Retrieve and deserialize the pending task state for a conversation."""
        row = (
            self.db.query(PendingTaskDB)
            .filter(
                PendingTaskDB.conversation_id == conversation_id,
                PendingTaskDB.user_id == user_id,
            )
            .first()
        )
        if row is None:
            return None
        return PendingTaskState.model_validate_json(row.task_json)

    def upsert_pending_task(
        self, conversation_id: str, user_id: str, task_state: PendingTaskState
    ) -> PendingTaskState:
        """Create or update the active pending task for a conversation."""
        row = (
            self.db.query(PendingTaskDB)
            .filter(
                PendingTaskDB.conversation_id == conversation_id,
                PendingTaskDB.user_id == user_id,
            )
            .first()
        )
        serialized = task_state.model_dump_json()
        if row is None:
            row = PendingTaskDB(
                id=task_state.task_id,
                conversation_id=conversation_id,
                user_id=user_id,
                status=task_state.status.value,
                task_json=serialized,
            )
            self.db.add(row)
        else:
            row.id = task_state.task_id
            row.status = task_state.status.value
            row.task_json = serialized
            row.updated_at = utc_now()

        self.db.commit()
        return task_state

    def search_contacts(self, user_id: str, query: str) -> list[dict[str, str]]:
        """Search synthetic contacts strictly within the requesting user's directory."""
        cleaned = query.strip()
        if not cleaned:
            return []
        with self._lock:
            rows = (
                self.db.query(SyntheticContactDB)
                .filter(
                    SyntheticContactDB.user_id == user_id,
                    SyntheticContactDB.name.ilike(f"%{cleaned}%"),
                )
                .order_by(SyntheticContactDB.name.asc())
                .all()
            )
            return [
                {
                    "name": row.name,
                    "email": row.email,
                    "department": row.department,
                    "phone": row.phone,
                }
                for row in rows
            ]

    def find_duplicate_contacts(
        self,
        user_id: str,
        name: Optional[str] = None,
        email: Optional[str] = None,
        phone: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """Find potential duplicate contacts within the requesting user's directory."""
        filters = []
        if email and email.strip():
            filters.append(SyntheticContactDB.email.ilike(email.strip()))
        if name and name.strip():
            filters.append(SyntheticContactDB.name.ilike(name.strip()))
        if phone and phone.strip():
            filters.append(SyntheticContactDB.phone == phone.strip())
        if not filters:
            return []

        rows = (
            self.db.query(SyntheticContactDB)
            .filter(SyntheticContactDB.user_id == user_id, or_(*filters))
            .order_by(SyntheticContactDB.name.asc())
            .all()
        )
        return [
            {
                "name": row.name,
                "email": row.email,
                "department": row.department,
                "phone": row.phone,
            }
            for row in rows
        ]

    def create_or_update_contact(
        self,
        user_id: str,
        name: str,
        email: str,
        department: str,
        phone: str,
    ) -> dict[str, str]:
        """Insert or update a contact strictly in the requesting user's directory."""
        with self._lock:
            existing = None
            if email.strip():
                existing = (
                    self.db.query(SyntheticContactDB)
                    .filter(
                        SyntheticContactDB.user_id == user_id,
                        SyntheticContactDB.email.ilike(email.strip()),
                    )
                    .first()
                )
            if existing is None:
                existing = (
                    self.db.query(SyntheticContactDB)
                    .filter(
                        SyntheticContactDB.user_id == user_id,
                        SyntheticContactDB.name.ilike(name.strip()),
                    )
                    .first()
                )

            if existing is not None:
                existing.name = name
                existing.email = email
                existing.department = department
                existing.phone = phone
                row = existing
            else:
                row = SyntheticContactDB(
                    user_id=user_id,
                    name=name,
                    email=email,
                    department=department,
                    phone=phone,
                )
                self.db.add(row)

            self.db.commit()
            return {
                "name": row.name,
                "email": row.email,
                "department": row.department,
                "phone": row.phone,
            }

    def list_preferences(self, user_id: str) -> list[UserPreferenceDB]:
        """Return all persistent preferences for the given user."""
        return (
            self.db.query(UserPreferenceDB)
            .filter(UserPreferenceDB.user_id == user_id)
            .order_by(UserPreferenceDB.preference_key.asc())
            .all()
        )

    def upsert_preference(
        self,
        user_id: str,
        preference_key: str,
        preference_value: str,
        category: str = "general",
        source_text: Optional[str] = None,
    ) -> tuple[UserPreferenceDB, Optional[str]]:
        """Create or update a persistent user preference, returning any previous value."""
        row = (
            self.db.query(UserPreferenceDB)
            .filter(
                UserPreferenceDB.user_id == user_id,
                UserPreferenceDB.preference_key == preference_key,
            )
            .first()
        )
        previous_value: Optional[str] = None
        if row is not None:
            if row.preference_value != preference_value:
                previous_value = row.preference_value
            row.preference_value = preference_value
            row.category = category
            if source_text:
                row.source_text = source_text
            row.updated_at = utc_now()
        else:
            row = UserPreferenceDB(
                user_id=user_id,
                preference_key=preference_key,
                preference_value=preference_value,
                category=category,
                source_text=source_text,
            )
            self.db.add(row)

        self.db.commit()
        self.db.refresh(row)
        return row, previous_value

    def delete_preference(self, user_id: str, preference_key: str) -> bool:
        """Delete a user preference by key; return True if a row was removed."""
        row = (
            self.db.query(UserPreferenceDB)
            .filter(
                UserPreferenceDB.user_id == user_id,
                UserPreferenceDB.preference_key == preference_key,
            )
            .first()
        )
        if row is None:
            return False
        self.db.delete(row)
        self.db.commit()
        return True

    def list_contacts(self, user_id: str) -> list[dict[str, str]]:
        """Return all contacts belonging to the requesting user."""
        rows = (
            self.db.query(SyntheticContactDB)
            .filter(SyntheticContactDB.user_id == user_id)
            .order_by(SyntheticContactDB.name.asc())
            .all()
        )
        return [
            {
                "name": row.name,
                "email": row.email,
                "department": row.department,
                "phone": row.phone,
            }
            for row in rows
        ]

    def upsert_meeting(
        self,
        user_id: str,
        task_id: str,
        title: str,
        meeting_date: str,
        meeting_time: str,
        duration_minutes: int = 30,
        participants: Optional[list[str]] = None,
        is_internal: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Create or update a simulated meeting keyed by (user_id, task_id)."""
        with self._lock:
            row = (
                self.db.query(MeetingDB)
                .filter(MeetingDB.user_id == user_id, MeetingDB.task_id == task_id)
                .first()
            )
            participants_json = json.dumps(participants or [])
            if row is not None:
                row.title = title
                row.meeting_date = meeting_date
                row.meeting_time = meeting_time
                row.duration_minutes = duration_minutes
                row.participants_json = participants_json
                row.is_internal = is_internal
                row.status = "updated"
                row.updated_at = utc_now()
            else:
                row = MeetingDB(
                    user_id=user_id,
                    task_id=task_id,
                    title=title,
                    meeting_date=meeting_date,
                    meeting_time=meeting_time,
                    duration_minutes=duration_minutes,
                    participants_json=participants_json,
                    is_internal=is_internal,
                    status="scheduled",
                )
                self.db.add(row)

            self.db.commit()
            self.db.refresh(row)
            return self._serialize_meeting(row)

    def create_or_update_reminder(
        self,
        user_id: str,
        task_id: str,
        description: str,
        remind_at_date: Optional[str] = None,
        remind_at_time: Optional[str] = None,
        minutes_before: Optional[int] = None,
    ) -> dict[str, Any]:
        """Create or update a simulated reminder keyed by (user_id, task_id)."""
        with self._lock:
            row = (
                self.db.query(ReminderDB)
                .filter(ReminderDB.user_id == user_id, ReminderDB.task_id == task_id)
                .first()
            )
            if row is not None:
                row.description = description
                row.remind_at_date = remind_at_date
                row.remind_at_time = remind_at_time
                row.minutes_before = minutes_before
                row.status = "active"
                row.updated_at = utc_now()
            else:
                row = ReminderDB(
                    user_id=user_id,
                    task_id=task_id,
                    description=description,
                    remind_at_date=remind_at_date,
                    remind_at_time=remind_at_time,
                    minutes_before=minutes_before,
                    status="active",
                )
                self.db.add(row)

            self.db.commit()
            self.db.refresh(row)
            return self._serialize_reminder(row)

    def create_or_update_email_draft(
        self,
        user_id: str,
        task_id: str,
        recipient_name: str,
        subject: str,
        body: str,
        recipient_email: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create or update a simulated email draft (always stored as status='draft')."""
        with self._lock:
            row = (
                self.db.query(EmailDraftDB)
                .filter(EmailDraftDB.user_id == user_id, EmailDraftDB.task_id == task_id)
                .first()
            )
            if row is not None:
                row.recipient_name = recipient_name
                row.recipient_email = recipient_email
                row.subject = subject
                row.body = body
                row.status = "draft"
                row.updated_at = utc_now()
            else:
                row = EmailDraftDB(
                    user_id=user_id,
                    task_id=task_id,
                    recipient_name=recipient_name,
                    recipient_email=recipient_email,
                    subject=subject,
                    body=body,
                    status="draft",
                )
                self.db.add(row)

            self.db.commit()
            self.db.refresh(row)
            return self._serialize_email_draft(row)

    def list_meetings(self, user_id: str) -> list[dict[str, Any]]:
        """Return all simulated meetings for the specified user."""
        rows = (
            self.db.query(MeetingDB)
            .filter(MeetingDB.user_id == user_id)
            .order_by(MeetingDB.meeting_date.asc(), MeetingDB.meeting_time.asc())
            .all()
        )
        return [self._serialize_meeting(r) for r in rows]

    def list_reminders(self, user_id: str) -> list[dict[str, Any]]:
        """Return all simulated reminders for the specified user."""
        rows = (
            self.db.query(ReminderDB)
            .filter(ReminderDB.user_id == user_id)
            .order_by(ReminderDB.id.desc())
            .all()
        )
        return [self._serialize_reminder(r) for r in rows]

    def list_email_drafts(self, user_id: str) -> list[dict[str, Any]]:
        """Return all simulated email drafts for the specified user."""
        rows = (
            self.db.query(EmailDraftDB)
            .filter(EmailDraftDB.user_id == user_id)
            .order_by(EmailDraftDB.id.desc())
            .all()
        )
        return [self._serialize_email_draft(r) for r in rows]

    @staticmethod
    def _serialize_meeting(row: MeetingDB) -> dict[str, Any]:
        return {
            "id": row.id,
            "task_id": row.task_id,
            "title": row.title,
            "meeting_date": row.meeting_date,
            "meeting_time": row.meeting_time,
            "duration_minutes": row.duration_minutes,
            "participants": json.loads(row.participants_json or "[]"),
            "is_internal": row.is_internal,
            "status": row.status,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }

    @staticmethod
    def _serialize_reminder(row: ReminderDB) -> dict[str, Any]:
        return {
            "id": row.id,
            "task_id": row.task_id,
            "description": row.description,
            "remind_at_date": row.remind_at_date,
            "remind_at_time": row.remind_at_time,
            "minutes_before": row.minutes_before,
            "status": row.status,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }

    @staticmethod
    def _serialize_email_draft(row: EmailDraftDB) -> dict[str, Any]:
        return {
            "id": row.id,
            "task_id": row.task_id,
            "recipient_name": row.recipient_name,
            "recipient_email": row.recipient_email,
            "subject": row.subject,
            "body": row.body,
            "status": "draft",
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }
