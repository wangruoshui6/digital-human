import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

_REPO_ROOT = Path(__file__).resolve().parents[3]
_raw_sqlite_path = Path(os.getenv("SQLITE_PATH", "admin/backend/data/fay.db"))
SQLITE_PATH = str(_raw_sqlite_path if _raw_sqlite_path.is_absolute() else (_REPO_ROOT / _raw_sqlite_path))
Path(SQLITE_PATH).parent.mkdir(parents=True, exist_ok=True)
engine = create_engine(
    f"sqlite:///{SQLITE_PATH}", connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()
