"""Simulated multi-user authentication and authorization service (Feature 8)."""

import hashlib
import hmac
import logging
from typing import Optional

from app.config import Settings

logger = logging.getLogger(__name__)


class AuthenticationError(Exception):
    """Raised when credentials are missing (when required) or invalid (HTTP 401)."""


class AuthorizationError(Exception):
    """Raised when an authenticated identity attempts cross-user access (HTTP 403)."""


def _hash_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of a credential token so plaintext secrets are never stored."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


# Pre-registered simulated user identities mapped to SHA-256 hashed demo tokens.
REGISTERED_USER_TOKEN_HASHES: dict[str, str] = {
    "user_1": _hash_token("sk-user1-demo-token"),
    "user_2": _hash_token("sk-user2-demo-token"),
}


def sanitize_credentials(text: str) -> str:
    """Redact potential API keys or bearer tokens from logs and error payloads."""
    import re

    redacted = re.sub(r"AIza[0-9A-Za-z\-_]{10,}", "[REDACTED_API_KEY]", text)
    redacted = re.sub(r"AQ\.[0-9A-Za-z\-_]{10,}", "[REDACTED_API_KEY]", redacted)
    redacted = re.sub(
        r"(Bearer\s+)[A-Za-z0-9\-_\.]{6,}",
        r"\1[REDACTED_TOKEN]",
        redacted,
        flags=re.IGNORECASE,
    )
    redacted = re.sub(r"sk-[A-Za-z0-9\-_]{6,}", "[REDACTED_TOKEN]", redacted)
    return redacted


class AuthService:
    """Validates simulated user tokens and enforces strict user_id binding."""

    def __init__(self, settings: Settings) -> None:
        self.require_auth = bool(getattr(settings, "REQUIRE_AUTH", False))
        self._token_hashes = dict(REGISTERED_USER_TOKEN_HASHES)

    def authenticate_token(self, token: str) -> str:
        """Verify a bearer/header token and return its bound user_id."""
        candidate_hash = _hash_token(token.strip())
        for user_id, expected_hash in self._token_hashes.items():
            if hmac.compare_digest(candidate_hash, expected_hash):
                return user_id
        logger.warning("Rejected invalid authentication token.")
        raise AuthenticationError("Invalid authentication credentials.")

    @staticmethod
    def extract_token(
        authorization: Optional[str] = None,
        x_auth_token: Optional[str] = None,
    ) -> Optional[str]:
        """Extract raw token from Authorization Bearer header or X-Auth-Token header."""
        if x_auth_token and x_auth_token.strip():
            return x_auth_token.strip()
        if authorization and authorization.strip():
            parts = authorization.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
            raise AuthenticationError("Malformed Authorization header. Expected Bearer token.")
        return None

    def resolve_user_id(
        self,
        claimed_user_id: Optional[str],
        authorization: Optional[str] = None,
        x_auth_token: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve authoritative user_id from credentials and block cross-user spoofing."""
        token = self.extract_token(authorization=authorization, x_auth_token=x_auth_token)
        cleaned_claim = claimed_user_id.strip() if claimed_user_id and claimed_user_id.strip() else None

        if token is not None:
            authenticated_user = self.authenticate_token(token)
            if cleaned_claim is not None and cleaned_claim != authenticated_user:
                logger.warning(
                    "Authorization blocked: authenticated=%s attempted to act as user_id=%s",
                    authenticated_user,
                    cleaned_claim,
                )
                raise AuthorizationError(
                    "Authenticated user is not authorized to act on behalf of another user."
                )
            return authenticated_user

        if self.require_auth:
            raise AuthenticationError("Authentication token is required.")

        return cleaned_claim
