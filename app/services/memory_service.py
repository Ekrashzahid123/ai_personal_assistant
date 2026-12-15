"""Persistent cross-session user memory service (Feature 3)."""

import logging
from typing import Optional

from app.database.repository import AssistantRepository
from app.models.schemas import (
    ExtractedEntities,
    PreferenceOperation,
    PreferenceRecord,
)
from app.utils.date_parser import normalize_time

logger = logging.getLogger(__name__)

INTERNAL_MEETING_KEYWORDS = (
    "development team",
    "dev team",
    "engineering",
    "internal",
    "standup",
    "sprint",
    "team meeting",
)


class MemoryService:
    """Manages persistent user preferences, updates, removals, and conflict resolution."""

    def __init__(self, repository: AssistantRepository) -> None:
        self.repository = repository

    def list_preferences(self, user_id: str) -> list[PreferenceRecord]:
        """Return serialized persistent preferences for a user."""
        rows = self.repository.list_preferences(user_id=user_id)
        return [
            PreferenceRecord(
                preference_key=row.preference_key,
                preference_value=row.preference_value,
                category=row.category,
                source_text=row.source_text,
                updated_at=row.updated_at,
            )
            for row in rows
        ]

    def get_preferences_map(self, user_id: str) -> dict[str, str]:
        """Return active preferences as a key-value dict scoped to user_id."""
        rows = self.repository.list_preferences(user_id=user_id)
        return {row.preference_key: row.preference_value for row in rows}

    def remove_preference(self, user_id: str, key: str) -> bool:
        """Delete a preference key for a user."""
        return self.repository.delete_preference(
            user_id=user_id, preference_key=key.strip().lower()
        )

    def apply_operations(
        self,
        user_id: str,
        operations: list[PreferenceOperation],
    ) -> tuple[dict[str, str], list[str], list[str]]:
        """Persist preference set/remove operations and resolve conflicts cleanly."""
        applied: dict[str, str] = {}
        conflicts: list[str] = []
        notes: list[str] = []

        for op in operations:
            key = op.key.strip().lower().replace(" ", "_")
            if op.op == "remove":
                deleted = self.repository.delete_preference(
                    user_id=user_id, preference_key=key
                )
                if deleted:
                    notes.append(f"Removed preference '{key}'.")
                else:
                    notes.append(f"No saved preference found for '{key}'.")
                continue

            if op.value is None or not str(op.value).strip():
                continue
            value = str(op.value).strip()

            # Normalize time-based preference values consistently into HH:MM
            if "time" in key:
                normalized = normalize_time(value)
                if normalized is not None:
                    value = normalized

            _, previous = self.repository.upsert_preference(
                user_id=user_id,
                preference_key=key,
                preference_value=value,
                category=op.category or "general",
                source_text=op.source_text,
            )
            applied[key] = value
            if previous is not None:
                conflicts.append(
                    f"Updated existing preference '{key}' from '{previous}' to '{value}'."
                )
            else:
                notes.append(f"Saved preference '{key}' = '{value}'.")

        # Check cross-key conflicts (e.g., earliest_time > latest_time)
        prefs = self.get_preferences_map(user_id)
        earliest = prefs.get("internal_meeting_earliest_time")
        latest = prefs.get("internal_meeting_latest_time")
        if earliest and latest and earliest > latest:
            conflicts.append(
                f"Conflict detected: internal_meeting_earliest_time ({earliest}) is later than "
                f"internal_meeting_latest_time ({latest}). Please clarify which limit to keep."
            )

        logger.info(
            "Applied %d preference ops for user_id=%s (conflicts=%d)",
            len(operations),
            user_id,
            len(conflicts),
        )
        return applied, conflicts, notes

    def apply_scheduling_preferences(
        self,
        user_id: str,
        entities: ExtractedEntities,
        raw_message: str,
        llm_is_internal: Optional[bool],
    ) -> tuple[ExtractedEntities, dict[str, str], list[str]]:
        """Apply relevant scheduling preferences and flag conflicts without overwriting explicit user intent."""
        prefs = self.get_preferences_map(user_id)
        if not prefs:
            return entities, {}, []

        updated = entities.model_copy(deep=True)
        applied_prefs: dict[str, str] = {}
        conflicts: list[str] = []

        # Detect whether this meeting is internal
        text_blob = " ".join(
            [
                raw_message.lower(),
                (updated.contact_name or "").lower(),
                (updated.meeting_title or "").lower(),
                " ".join(updated.participants).lower(),
            ]
        )
        is_internal = (
            llm_is_internal
            if llm_is_internal is not None
            else any(kw in text_blob for kw in INTERNAL_MEETING_KEYWORDS)
        )
        if is_internal:
            updated.is_internal_meeting = True

        # Apply default duration if user did not specify one
        default_dur_raw = prefs.get("default_meeting_duration_minutes")
        if default_dur_raw and updated.meeting_duration_minutes is None:
            try:
                updated.meeting_duration_minutes = int(default_dur_raw)
                applied_prefs["default_meeting_duration_minutes"] = default_dur_raw
            except ValueError:
                pass

        # Apply earliest meeting time constraints
        earliest_limit = (
            prefs.get("internal_meeting_earliest_time")
            if is_internal
            else None
        ) or prefs.get("no_meetings_before_time")

        if earliest_limit:
            pref_key = (
                "internal_meeting_earliest_time"
                if is_internal and "internal_meeting_earliest_time" in prefs
                else "no_meetings_before_time"
            )
            applied_prefs[pref_key] = earliest_limit
            if updated.meeting_time and updated.meeting_time < earliest_limit:
                conflicts.append(
                    f"Requested time {updated.meeting_time} conflicts with your saved preference "
                    f"({pref_key}: not before {earliest_limit})."
                )

        return updated, applied_prefs, conflicts
