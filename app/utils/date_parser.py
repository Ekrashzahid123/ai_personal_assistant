"""Timezone-aware date, time, and reminder-offset parsing utilities."""

from datetime import datetime, timedelta
import re
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from dateutil import parser as dateutil_parser


WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

VAGUE_TIME_WORDS = {
    "morning",
    "afternoon",
    "evening",
    "night",
    "later",
    "soon",
    "sometime",
    "flexible",
    "anytime",
    "tbd",
}

WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty-five": 45,
    "half": 30,
}


class InvalidTimezoneError(ValueError):
    """Raised when an unknown IANA timezone string is provided."""


def get_current_datetime(
    timezone_name: Optional[str], default_timezone: str = "UTC"
) -> tuple[datetime, str]:
    """Return current datetime in the validated user or default timezone."""
    tz_name = timezone_name or default_timezone
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise InvalidTimezoneError(f"Unsupported timezone: '{tz_name}'.") from exc
    return datetime.now(tz), tz_name


def resolve_date(
    date_text: Optional[str],
    timezone_name: str = "UTC",
    reference_dt: Optional[datetime] = None,
) -> Optional[str]:
    """Resolve natural-language or ISO date strings to YYYY-MM-DD relative to reference_dt."""
    if not date_text:
        return None

    cleaned = date_text.strip().lower()
    if not cleaned:
        return None

    if reference_dt is None:
        reference_dt, _ = get_current_datetime(timezone_name)
    ref_date = reference_dt.date()

    # Exact ISO date shortcut
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
        return cleaned

    if cleaned in {"today", "tonight"}:
        return ref_date.isoformat()

    if cleaned in {"tomorrow", "tmrw", "tom"}:
        return (ref_date + timedelta(days=1)).isoformat()

    if cleaned in {"day after tomorrow", "overmorrow"}:
        return (ref_date + timedelta(days=2)).isoformat()

    if cleaned == "next week":
        return (ref_date + timedelta(days=7)).isoformat()

    in_days_match = re.fullmatch(r"in\s+(\d+)\s+days?", cleaned)
    if in_days_match:
        return (ref_date + timedelta(days=int(in_days_match.group(1)))).isoformat()

    in_weeks_match = re.fullmatch(r"in\s+(\d+)\s+weeks?", cleaned)
    if in_weeks_match:
        return (ref_date + timedelta(weeks=int(in_weeks_match.group(1)))).isoformat()

    weekday_match = re.fullmatch(r"(?:(this|next|on)\s+)?([a-z]+)", cleaned)
    if weekday_match:
        modifier, day_token = weekday_match.groups()
        if day_token in WEEKDAYS:
            target_weekday = WEEKDAYS[day_token]
            days_ahead = (target_weekday - ref_date.weekday()) % 7
            if modifier == "next":
                days_ahead = days_ahead + 7 if days_ahead != 0 else 7
            elif days_ahead == 0 and modifier != "this":
                # Upcoming weekday defaults to next week if same day unless explicitly "this"
                days_ahead = 7
            return (ref_date + timedelta(days=days_ahead)).isoformat()

    # Fallback: explicit calendar date parsing (e.g., "Dec 20", "20 December 2026")
    try:
        parsed = dateutil_parser.parse(
            date_text,
            default=reference_dt.replace(hour=0, minute=0, second=0, microsecond=0),
            fuzzy=False,
        )
        return parsed.date().isoformat()
    except (ValueError, OverflowError):
        return None


def normalize_time(time_text: Optional[str]) -> Optional[str]:
    """Normalize explicit clock time strings into 24-hour HH:MM format."""
    if not time_text:
        return None

    cleaned = time_text.strip().lower()
    if not cleaned:
        return None

    # Never invent an exact clock time for vague descriptors
    if any(word in cleaned.split() for word in VAGUE_TIME_WORDS):
        return None

    if cleaned == "noon":
        return "12:00"
    if cleaned == "midnight":
        return "00:00"

    # Match 12h or 24h formats like "2 PM", "2:30pm", "14:00", "9"
    match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", cleaned)
    if not match:
        return None

    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    meridiem = match.group(3)

    if minute > 59:
        return None

    if meridiem:
        if hour < 1 or hour > 12:
            return None
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
    else:
        if hour > 23:
            return None

    return f"{hour:02d}:{minute:02d}"


def parse_reminder_minutes(reminder_text: Optional[str]) -> Optional[int]:
    """Parse reminder lead-time phrases like '1 hour before' into minutes."""
    if not reminder_text:
        return None

    cleaned = reminder_text.strip().lower()
    if not cleaned:
        return None

    if "half an hour" in cleaned or "half hour" in cleaned:
        return 30

    # Replace spelled-out numbers like "one hour before" -> "1 hour before"
    for word, num in WORD_NUMBERS.items():
        cleaned = re.sub(rf"\b{re.escape(word)}\b", str(num), cleaned)

    match = re.search(
        r"(\d+)\s*(minute|minutes|min|mins|m|hour|hours|hr|hrs|h|day|days|d)\b",
        cleaned,
    )
    if not match:
        return None

    amount = int(match.group(1))
    unit = match.group(2)

    if unit.startswith("m"):
        return amount
    if unit.startswith("h"):
        return amount * 60
    if unit.startswith("d"):
        return amount * 1440
    return None
