"""Business card validation, duplicate detection, and contact persistence (Feature 4)."""

import logging
import re
from typing import Optional

from app.database.repository import AssistantRepository
from app.models.schemas import ExtractedBusinessCard

logger = logging.getLogger(__name__)

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


class CardService:
    """Validates extracted business card data, flags uncertain fields, and checks duplicates."""

    def __init__(self, repository: AssistantRepository) -> None:
        self.repository = repository

    def validate_and_check_duplicates(
        self, user_id: str, card: ExtractedBusinessCard
    ) -> tuple[ExtractedBusinessCard, list[str], list[dict[str, str]]]:
        """Validate card fields and check user-scoped contacts for duplicates."""
        cleaned = ExtractedBusinessCard(
            name=card.name.strip() if card.name else None,
            email=card.email.strip() if card.email else None,
            phone=card.phone.strip() if card.phone else None,
            company=card.company.strip() if card.company else None,
            title=card.title.strip() if card.title else None,
            uncertain_fields=list(card.uncertain_fields),
            raw_notes=card.raw_notes,
        )

        uncertain: list[str] = []
        for field in cleaned.uncertain_fields:
            if field not in uncertain:
                uncertain.append(field)

        if not cleaned.name:
            if "name" not in uncertain:
                uncertain.append("name")

        if cleaned.email and not EMAIL_REGEX.match(cleaned.email):
            if "email" not in uncertain:
                uncertain.append("email")

        if cleaned.phone:
            digits = re.sub(r"\D", "", cleaned.phone)
            if len(digits) < 7 and "phone" not in uncertain:
                uncertain.append("phone")

        cleaned.uncertain_fields = uncertain

        duplicates = self.repository.find_duplicate_contacts(
            user_id=user_id,
            name=cleaned.name,
            email=cleaned.email,
            phone=cleaned.phone,
        )

        logger.info(
            "Validated business card for user_id=%s name=%s uncertain=%s duplicates=%d",
            user_id,
            cleaned.name,
            uncertain,
            len(duplicates),
        )
        return cleaned, uncertain, duplicates

    def save_card_contact(
        self, user_id: str, card: ExtractedBusinessCard
    ) -> Optional[dict[str, str]]:
        """Persist a validated business card into the user's synthetic contacts directory."""
        if not card.name:
            return None

        dept_parts = [p for p in (card.title, card.company) if p]
        department = " @ ".join(dept_parts) if dept_parts else "External Contact"
        return self.repository.create_or_update_contact(
            user_id=user_id,
            name=card.name,
            email=card.email or "not-provided@unknown.test",
            department=department,
            phone=card.phone or "not-provided",
        )
