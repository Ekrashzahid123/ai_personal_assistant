"""SQLAlchemy ORM models for conversations, messages, pending tasks, and synthetic contacts."""

from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class ConversationDB(Base):
    """Represents a user-scoped conversation session."""

    __tablename__ = "conversations"

    id = Column(String(100), primary_key=True, index=True)
    user_id = Column(String(100), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    messages = relationship(
        "MessageDB",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="MessageDB.id",
    )
    pending_task = relationship(
        "PendingTaskDB",
        back_populates="conversation",
        uselist=False,
        cascade="all, delete-orphan",
    )


class MessageDB(Base):
    """Stores individual chat messages within a conversation."""

    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(
        String(100),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id = Column(String(100), nullable=False, index=True)
    role = Column(String(20), nullable=False)  # "user" or "assistant"
    content = Column(Text, nullable=False)
    metadata_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    conversation = relationship("ConversationDB", back_populates="messages")


class PendingTaskDB(Base):
    """Stores the active structured task state for a conversation."""

    __tablename__ = "pending_tasks"

    id = Column(String(100), primary_key=True)
    conversation_id = Column(
        String(100),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    user_id = Column(String(100), nullable=False, index=True)
    status = Column(String(50), nullable=False)
    task_json = Column(Text, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    conversation = relationship("ConversationDB", back_populates="pending_task")


class SyntheticContactDB(Base):
    """Synthetic per-user contact directory used for ambiguity detection and contact search."""

    __tablename__ = "synthetic_contacts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, index=True)
    name = Column(String(150), nullable=False)
    email = Column(String(200), nullable=False)
    department = Column(String(100), nullable=False)
    phone = Column(String(50), nullable=False)


class UserPreferenceDB(Base):
    """Stores persistent cross-session user preferences (Feature 3)."""

    __tablename__ = "user_preferences"
    __table_args__ = (
        UniqueConstraint("user_id", "preference_key", name="uq_user_pref_key"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, index=True)
    preference_key = Column(String(120), nullable=False)
    preference_value = Column(String(500), nullable=False)
    category = Column(String(60), nullable=False, default="general")
    source_text = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class MeetingDB(Base):
    """Stores simulated scheduled/updated calendar meetings scoped by user_id."""

    __tablename__ = "meetings"
    __table_args__ = (
        UniqueConstraint("user_id", "task_id", name="uq_meeting_user_task"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, index=True)
    task_id = Column(String(100), nullable=False, index=True)
    title = Column(String(200), nullable=False)
    meeting_date = Column(String(20), nullable=False)
    meeting_time = Column(String(10), nullable=False)
    duration_minutes = Column(Integer, nullable=False, default=30)
    participants_json = Column(Text, nullable=False, default="[]")
    is_internal = Column(Boolean, nullable=True)
    status = Column(String(30), nullable=False, default="scheduled")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class ReminderDB(Base):
    """Stores simulated tasks/reminders scoped by user_id."""

    __tablename__ = "reminders"
    __table_args__ = (
        UniqueConstraint("user_id", "task_id", name="uq_reminder_user_task"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, index=True)
    task_id = Column(String(100), nullable=False, index=True)
    description = Column(String(300), nullable=False)
    remind_at_date = Column(String(20), nullable=True)
    remind_at_time = Column(String(10), nullable=True)
    minutes_before = Column(Integer, nullable=True)
    status = Column(String(30), nullable=False, default="active")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class EmailDraftDB(Base):
    """Stores simulated email drafts (status='draft', never sent) scoped by user_id."""

    __tablename__ = "email_drafts"
    __table_args__ = (
        UniqueConstraint("user_id", "task_id", name="uq_draft_user_task"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, index=True)
    task_id = Column(String(100), nullable=False, index=True)
    recipient_name = Column(String(150), nullable=False)
    recipient_email = Column(String(200), nullable=True)
    subject = Column(String(250), nullable=False)
    body = Column(Text, nullable=False)
    status = Column(String(30), nullable=False, default="draft")
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )
