"""
Database Base Configuration

Defines SQLAlchemy declarative base and metadata for all models.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.pool import StaticPool
import logging

log = logging.getLogger(__name__)

# Base class for all ORM models
Base = declarative_base()


class DatabaseConfig:
    """Database configuration for different environments."""

    @staticmethod
    def get_sqlite_url(db_path: str = "trading_bot.db") -> str:
        """Get SQLite connection URL (for development/testing)."""
        return f"sqlite:///{db_path}"

    @staticmethod
    def get_postgresql_url(
        host: str = "localhost",
        port: int = 5432,
        user: str = "trading_bot",
        password: str = "trading_bot",
        database: str = "trading_bot"
    ) -> str:
        """Get PostgreSQL connection URL (for production)."""
        return f"postgresql://{user}:{password}@{host}:{port}/{database}"


class Database:
    """
    Database connection manager.

    Handles SQLAlchemy engine creation, session management,
    and provides context managers for transactions.
    """

    def __init__(self, database_url: str, echo: bool = False):
        """
        Initialize database connection.

        Args:
            database_url: SQLAlchemy database URL
            echo: Enable SQL logging (debug mode)
        """
        self.database_url = database_url
        self.echo = echo

        # Create engine
        if "sqlite" in database_url:
            # SQLite doesn't support connection pooling well
            self.engine = create_engine(
                database_url,
                echo=echo,
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
        else:
            # PostgreSQL with connection pooling
            self.engine = create_engine(
                database_url,
                echo=echo,
                pool_pre_ping=True,  # Verify connections before use
                pool_size=10,
                max_overflow=20,
            )

        # Session factory
        self.SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=self.engine
        )

    def create_all(self):
        """Create all tables in the database."""
        Base.metadata.create_all(bind=self.engine)
        log.info(f"Database tables created: {list(Base.metadata.tables.keys())}")

    def drop_all(self):
        """Drop all tables (use with caution!)."""
        Base.metadata.drop_all(bind=self.engine)
        log.warning("All database tables dropped!")

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    def __enter__(self) -> Session:
        """Context manager entry."""
        self.session = self.get_session()
        return self.session

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if exc_type:
            self.session.rollback()
        self.session.close()


# Global database instance (initialized on app startup)
_db = None


def init_db(database_url: str = None, echo: bool = False) -> Database:
    """
    Initialize global database instance.

    Args:
        database_url: SQLAlchemy URL (defaults to SQLite)
        echo: Enable SQL logging

    Returns:
        Database instance
    """
    global _db

    if database_url is None:
        database_url = DatabaseConfig.get_sqlite_url()

    _db = Database(database_url, echo=echo)
    _db.create_all()
    return _db


def get_db() -> Database:
    """Get the global database instance."""
    global _db
    if _db is None:
        init_db()
    return _db
