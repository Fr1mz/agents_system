import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ===== DATABASE =====
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "5432")
    DB_NAME = os.getenv("DB_NAME", "")
    DB_USER = os.getenv("DB_USER", "")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "")

    # ===== MODEL =====
    VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    MODEL_NAME = os.getenv("MODEL_NAME", "")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")

    # ===== RETRIEVER (SQL) =====
    DB_RETRIEVER_PRESELECT = int(os.getenv("DB_RETRIEVER_PRESELECT", "8"))
    DB_RETRIEVER_TOP_K = int(os.getenv("DB_RETRIEVER_TOP_K", "3"))

    # ===== PERMISSIONS =====
    SQL_PERMISSIONS = {
        "select": os.getenv("SQL_ALLOW_SELECT", "true").lower() == "true",
        "insert": os.getenv("SQL_ALLOW_INSERT", "false").lower() == "true",
        "update": os.getenv("SQL_ALLOW_UPDATE", "false").lower() == "true",
        "delete": os.getenv("SQL_ALLOW_DELETE", "false").lower() == "true",
        "alter": os.getenv("SQL_ALLOW_ALTER", "false").lower() == "true",
        "drop": os.getenv("SQL_ALLOW_DROP", "false").lower() == "true",
        "create": os.getenv("SQL_ALLOW_CREATE", "false").lower() == "true",
    }

    # ===== SYSTEM =====
    HTTP_TIMEOUT = int(os.getenv("HTTP_TIMEOUT", "120"))
    CHAT_HISTORY_LIMIT = int(os.getenv("CHAT_HISTORY_LIMIT", "6"))
    SQL_EXECUTION_ENABLED = os.getenv("SQL_EXECUTION_ENABLED", "true").lower() == "true"

    @classmethod
    def db_url(cls):
        return (
            f"postgresql+psycopg://{cls.DB_USER}:{cls.DB_PASSWORD}"
            f"@{cls.DB_HOST}:{cls.DB_PORT}/{cls.DB_NAME}"
        )

    @classmethod
    def vllm_chat_url(cls):
        return f"{cls.VLLM_BASE_URL}/chat/completions"