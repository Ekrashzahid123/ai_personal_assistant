"""Context retrieval service for building conversation history and task state."""

import logging
from typing import Optional

from app.database.repository import AssistantRepository
from app.models.schemas import PendingTaskState, TaskStatus

logger = logging.getLogger(__name__)


class ContextService:
    """Fetches relevant conversation history and active pending task state."""

    def __init__(self, repository: AssistantRepository, message_limit: int = 10) -> None:
        self.repository = repository
        self.message_limit = message_limit

    def get_conversation_context(
        self, conversation_id: str, user_id: str
    ) -> tuple[list[dict[str, str]], Optional[PendingTaskState]]:
        """Retrieve recent messages and active pending task for a user's conversation."""
        recent_rows = self.repository.get_recent_messages(
            conversation_id=conversation_id,
            user_id=user_id,
            limit=self.message_limit,
        )
        context_messages = [
            {"role": row.role, "content": row.content} for row in recent_rows
        ]

        pending_task = self.repository.get_pending_task(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        # Do not carry over cancelled tasks; keep completed tasks so edits require re-approval
        if pending_task is not None and pending_task.status == TaskStatus.CANCELLED:
            pending_task = None

        logger.debug(
            "Loaded %d context messages and pending_task=%s for conversation_id=%s",
            len(context_messages),
            pending_task.task_id if pending_task else None,
            conversation_id,
        )
        return context_messages, pending_task
