"""Admin backend test fixtures."""

import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_TEST_DB_DIR = tempfile.TemporaryDirectory(prefix="dh_admin_test_")
os.environ["SQLITE_PATH"] = str(Path(_TEST_DB_DIR.name) / "test_admin.db")

import app.auth as _auth  # noqa: E402
from app.database import Base, engine  # noqa: E402

_auth._CRED_FILE = Path(_TEST_DB_DIR.name) / "admin_credentials.txt"

from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _dispose_test_engine():
    yield
    engine.dispose()


@pytest.fixture
def client():
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as c:
        yield c
    Base.metadata.drop_all(bind=engine)
