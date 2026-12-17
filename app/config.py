"""Настройки проекта.

Все секреты и параметры читаются из переменных окружения (или из файла .env
в корне проекта), чтобы ключи не попадали в репозиторий.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- LLM (GigaChat через OpenAI-совместимый API) ---
GIGACHAT_KEY = os.getenv("GIGACHAT_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://foundation-models.api.cloud.ru/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "GigaChat/GigaChat-3-Pro")

# --- T-Invest API (песочница) ---
TINVEST_TOKEN = os.getenv("TINVEST_TOKEN", "")
TINVEST_BASE_URL = os.getenv(
    "TINVEST_BASE_URL", "https://sandbox-invest-public-api.tbank.ru/rest/"
)
# Официальный MCP-сервер Т-Инвестиций (песочница)
TINVEST_MCP_URL = os.getenv("TINVEST_MCP_URL", "https://sandbox-invest-public-api.tbank.ru/mcp")
# Откуда агент берёт инструменты для чтения данных: "rest" (свои инструменты) или "mcp"
TOOLS_BACKEND = os.getenv("TOOLS_BACKEND", "rest").lower()
# Какие инструменты MCP-сервера отдавать модели (через запятую); пусто - набор по умолчанию
MCP_TOOLS = os.getenv("MCP_TOOLS", "")
# Путь к корневому сертификату Минцифры (если сервер отвечает ошибкой SSL)
TINVEST_CA_FILE = os.getenv("TINVEST_CA_FILE", "")

# --- Поиск (опционально) ---
WIKI_LANG = os.getenv("WIKI_LANG", "ru")

# --- Хранилища ---
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINTS_DB = DATA_DIR / "checkpoints.sqlite"
MEMORY_FILE = DATA_DIR / "memory.json"

# Сколько последних сообщений диалога передавать в LLM
HISTORY_WINDOW = int(os.getenv("HISTORY_WINDOW", "8"))
