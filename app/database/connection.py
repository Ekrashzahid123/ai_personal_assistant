"""Database engine, session management, initialization, and synthetic data seeding."""

import logging
from typing import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.database.models import Base, SyntheticContactDB

logger = logging.getLogger(__name__)

SYNTHETIC_CONTACTS_SEED = [
    # user_1 contacts (includes two Ahmeds to demonstrate ambiguity detection)
    {
        "user_id": "user_1",
        "name": "Ahmed Khan",
        "email": "ahmed.khan@axiscyber.test",
        "department": "Engineering",
        "phone": "+92-300-1110001",
    },
    {
        "user_id": "user_1",
        "name": "Ahmed Ali",
        "email": "ahmed.ali@axiscyber.test",
        "department": "Sales",
        "phone": "+92-300-1110002",
    },
    {
        "user_id": "user_1",
        "name": "Usman Tariq",
        "email": "usman.tariq@axiscyber.test",
        "department": "Product",
        "phone": "+92-300-1110003",
    },
    {
        "user_id": "user_1",
        "name": "Sara Malik",
        "email": "sara.malik@axiscyber.test",
        "department": "Design",
        "phone": "+92-300-1110004",
    },
    {
        "user_id": "user_1",
        "name": "Bilal Raza",
        "email": "bilal.raza@axiscyber.test",
        "department": "Finance",
        "phone": "+92-300-1110005",
    },
    # user_2 contacts (completely isolated from user_1)
    {
        "user_id": "user_2",
        "name": "Zainab Noor",
        "email": "zainab.noor@client.test",
        "department": "Operations",
        "phone": "+92-300-2220001",
    },
    {
        "user_id": "user_2",
        "name": "Hamza Sheikh",
        "email": "hamza.sheikh@client.test",
        "department": "Legal",
        "phone": "+92-300-2220002",
    },
]


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine compatible with both SQLite and PostgreSQL."""
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a configured sessionmaker bound to the provided engine."""
    return sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def seed_synthetic_contacts(session: Session) -> None:
    """Populate synthetic contacts if the table is empty."""
    existing = session.query(SyntheticContactDB).first()
    if existing is not None:
        return
    for contact in SYNTHETIC_CONTACTS_SEED:
        session.add(SyntheticContactDB(**contact))
    session.commit()
    logger.info("Seeded %d synthetic contacts.", len(SYNTHETIC_CONTACTS_SEED))


def init_db(engine: Engine) -> None:
    """Create database tables and seed synthetic reference data."""
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)
    with session_factory() as session:
        seed_synthetic_contacts(session)


def check_db_health(engine: Engine) -> bool:
    """Verify database connectivity with a lightweight query."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        return False


_default_settings = get_settings()
default_engine = create_db_engine(_default_settings.DATABASE_URL)
SessionLocal = create_session_factory(default_engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
