"""FastAPI application entry point and HTTP endpoint definitions."""

from contextlib import asynccontextmanager
import logging
from typing import Generator, Optional

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from pydantic import ValidationError
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.config import Settings, get_settings, setup_logging
from app.database.connection import (
    check_db_health,
    create_db_engine,
    create_session_factory,
    init_db,
)
from app.database.repository import (
    AssistantRepository,
    ConversationNotFoundError,
    UnauthorizedConversationAccessError,
)
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationHistoryResponse,
    HealthResponse,
    PreferencesListResponse,
    WorkspaceResponse,
)
from app.services.auth_service import (
    AuthService,
    AuthenticationError,
    AuthorizationError,
    sanitize_credentials,
)
from app.services.conversation_service import ConversationService
from app.services.crew_service import CrewExecutionError, CrewExecutionService
from app.services.llm_service import LLMService, LLMServiceError
from app.utils.date_parser import InvalidTimezoneError

logger = logging.getLogger(__name__)


ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024


def create_app(
    settings: Optional[Settings] = None,
    engine_override: Optional[Engine] = None,
    llm_service_override: Optional[LLMService] = None,
    crew_service_override: Optional[CrewExecutionService] = None,
) -> FastAPI:
    """Build and configure a FastAPI application instance."""
    cfg = settings or get_settings()
    setup_logging(cfg.LOG_LEVEL)

    engine = engine_override or create_db_engine(cfg.DATABASE_URL)
    session_factory = create_session_factory(engine)
    llm_service = llm_service_override or LLMService(settings=cfg)
    auth_service = AuthService(settings=cfg)
    crew_service = crew_service_override or CrewExecutionService(
        settings=cfg,
        allow_tool_fallback=(llm_service_override is not None),
    )

    def resolve_effective_user_id(
        claimed_user_id: Optional[str],
        authorization: Optional[str],
        x_auth_token: Optional[str],
        require_non_empty: bool = True,
    ) -> Optional[str]:
        try:
            resolved = auth_service.resolve_user_id(
                claimed_user_id=claimed_user_id,
                authorization=authorization,
                x_auth_token=x_auth_token,
            )
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
            ) from exc
        except AuthorizationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc

        if require_non_empty and not resolved:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="user_id or authentication token is required.",
            )
        return resolved

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db(engine)
        logger.info("%s initialized (env=%s)", cfg.APP_NAME, cfg.APP_ENV)
        yield

    application = FastAPI(
        title=cfg.APP_NAME,
        version=cfg.APP_VERSION,
        description=(
            "AI Personal Assistant implementing Intelligent Request Understanding "
            "and Contextual Conversation using FastAPI, Gemini API, Pydantic, and SQLite."
        ),
        lifespan=lifespan,
    )

    def get_db_session() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    def get_conversation_service(
        db: Session = Depends(get_db_session),
    ) -> ConversationService:
        repo = AssistantRepository(db)
        return ConversationService(
            repository=repo,
            llm_service=llm_service,
            settings=cfg,
            crew_service=crew_service,
        )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check() -> HealthResponse:
        """Check application, database, and LLM configuration status."""
        db_ok = check_db_health(engine)
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            app_name=cfg.APP_NAME,
            version=cfg.APP_VERSION,
            database_status="connected" if db_ok else "error",
            llm_provider="gemini",
            llm_configured=bool(cfg.GEMINI_API_KEY) or llm_service_override is not None,
        )

    @application.post("/chat", response_model=ChatResponse, tags=["Assistant"])
    def chat(
        request: ChatRequest,
        authorization: Optional[str] = Header(default=None),
        x_auth_token: Optional[str] = Header(default=None, alias="X-Auth-Token"),
        service: ConversationService = Depends(get_conversation_service),
    ) -> ChatResponse:
        """Process a natural-language user request with contextual state."""
        effective_user = resolve_effective_user_id(
            claimed_user_id=request.user_id,
            authorization=authorization,
            x_auth_token=x_auth_token,
        )
        secured_request = request.model_copy(update={"user_id": effective_user})
        try:
            return service.handle_chat(secured_request)
        except InvalidTimezoneError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except UnauthorizedConversationAccessError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        except LLMServiceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=sanitize_credentials(str(exc)),
            ) from exc
        except CrewExecutionError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=sanitize_credentials(str(exc)),
            ) from exc

    @application.post("/chat/upload", response_model=ChatResponse, tags=["Assistant"])
    async def chat_with_business_card(
        user_id: str = Form(...),
        message: str = Form(...),
        conversation_id: Optional[str] = Form(default=None),
        timezone: Optional[str] = Form(default=None),
        simulate_failure_tool: Optional[str] = Form(default=None),
        authorization: Optional[str] = Header(default=None),
        x_auth_token: Optional[str] = Header(default=None, alias="X-Auth-Token"),
        file: UploadFile = File(...),
        service: ConversationService = Depends(get_conversation_service),
    ) -> ChatResponse:
        """Process an uploaded business card image together with natural-language instructions."""
        effective_user = resolve_effective_user_id(
            claimed_user_id=user_id,
            authorization=authorization,
            x_auth_token=x_auth_token,
        )
        content_type = (file.content_type or "").lower()
        if content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type '{content_type}'. Allowed: PNG, JPEG, WEBP.",
            )

        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty.",
            )
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image exceeds 5 MB limit.",
            )

        try:
            chat_req = ChatRequest(
                user_id=effective_user,
                conversation_id=conversation_id,
                message=message,
                timezone=timezone,
                simulate_failure_tool=simulate_failure_tool or None,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=exc.errors(),
            ) from exc

        normalized_mime = "image/jpeg" if content_type == "image/jpg" else content_type
        try:
            return service.handle_upload_chat(
                request=chat_req,
                image_bytes=image_bytes,
                mime_type=normalized_mime,
            )
        except InvalidTimezoneError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except UnauthorizedConversationAccessError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        except LLMServiceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=sanitize_credentials(str(exc)),
            ) from exc
        except CrewExecutionError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=sanitize_credentials(str(exc)),
            ) from exc

    @application.get(
        "/preferences",
        response_model=PreferencesListResponse,
        tags=["Memory"],
    )
    def list_user_preferences(
        user_id: Optional[str] = Query(default=None),
        authorization: Optional[str] = Header(default=None),
        x_auth_token: Optional[str] = Header(default=None, alias="X-Auth-Token"),
        service: ConversationService = Depends(get_conversation_service),
    ) -> PreferencesListResponse:
        """Retrieve persistent preferences for the specified user."""
        effective_user = resolve_effective_user_id(
            claimed_user_id=user_id,
            authorization=authorization,
            x_auth_token=x_auth_token,
        )
        return PreferencesListResponse(
            user_id=effective_user,
            preferences=service.list_preferences(user_id=effective_user),
        )

    @application.delete("/preferences/{preference_key}", tags=["Memory"])
    def delete_user_preference(
        preference_key: str,
        user_id: Optional[str] = Query(default=None),
        authorization: Optional[str] = Header(default=None),
        x_auth_token: Optional[str] = Header(default=None, alias="X-Auth-Token"),
        service: ConversationService = Depends(get_conversation_service),
    ) -> dict[str, str]:
        """Remove a persistent preference for the specified user."""
        effective_user = resolve_effective_user_id(
            claimed_user_id=user_id,
            authorization=authorization,
            x_auth_token=x_auth_token,
        )
        deleted = service.delete_preference(
            user_id=effective_user,
            preference_key=preference_key,
        )
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Preference '{preference_key}' not found for user '{effective_user}'.",
            )
        return {"status": "deleted", "preference_key": preference_key}

    @application.get(
        "/workspace",
        response_model=WorkspaceResponse,
        tags=["Workspace"],
    )
    def get_workspace(
        user_id: Optional[str] = Query(default=None),
        authorization: Optional[str] = Header(default=None),
        x_auth_token: Optional[str] = Header(default=None, alias="X-Auth-Token"),
        service: ConversationService = Depends(get_conversation_service),
    ) -> WorkspaceResponse:
        """Inspect persisted contacts, meetings, reminders, and email drafts for a user."""
        effective_user = resolve_effective_user_id(
            claimed_user_id=user_id,
            authorization=authorization,
            x_auth_token=x_auth_token,
        )
        return service.get_workspace(user_id=effective_user)

    @application.get(
        "/conversations/{conversation_id}",
        response_model=ConversationHistoryResponse,
        tags=["Conversations"],
    )
    def get_conversation(
        conversation_id: str,
        user_id: Optional[str] = Query(
            default=None,
            description="User ID (or supply Bearer / X-Auth-Token) to verify conversation ownership.",
        ),
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
        authorization: Optional[str] = Header(default=None),
        x_auth_token: Optional[str] = Header(default=None, alias="X-Auth-Token"),
        service: ConversationService = Depends(get_conversation_service),
    ) -> ConversationHistoryResponse:
        """Retrieve conversation history and pending task state."""
        effective_user_id = resolve_effective_user_id(
            claimed_user_id=user_id or x_user_id,
            authorization=authorization,
            x_auth_token=x_auth_token,
            require_non_empty=False,
        )
        try:
            return service.get_history(
                conversation_id=conversation_id,
                user_id=effective_user_id,
            )
        except ConversationNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except UnauthorizedConversationAccessError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc

    return application


app = create_app()
