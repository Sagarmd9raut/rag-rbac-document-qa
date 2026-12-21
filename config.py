"""Central configuration. Every setting comes from environment variables (.env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _bool(name, default="false"):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


def _path(name, default):
    p = Path(os.environ.get(name, default))
    return str(p if p.is_absolute() else BASE_DIR / p)


SECRET_KEY = os.environ.get("SECRET_KEY", "")
DATABASE_PATH = _path("DATABASE_PATH", "data/app.db")
SESSION_COOKIE_SECURE = _bool("SESSION_COOKIE_SECURE")

MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 10)
MAX_QUESTION_CHARS = _int("MAX_QUESTION_CHARS", 1000)
ALLOWED_EXTENSIONS = {"pdf", "txt", "md"}

CHUNK_SIZE = _int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 150)
TOP_K = _int("TOP_K", 4)
SIMILARITY_THRESHOLD = _float("SIMILARITY_THRESHOLD", 0.30)
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "sentence-transformers").strip().lower()
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "none").strip().lower()
LLM_TIMEOUT = _int("LLM_TIMEOUT", 30)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

SEED_ADMIN_PASSWORD = os.environ.get("SEED_ADMIN_PASSWORD", "Admin@12345")
SEED_VIEWER_PASSWORD = os.environ.get("SEED_VIEWER_PASSWORD", "Viewer@12345")
