"""Долгосрочная память агента.

Краткосрочная память (история диалога) хранится в состоянии графа и сохраняется
чекпоинтером LangGraph по thread_id. Здесь хранится то, что должно жить дольше
одного диалога: факты о пользователе и id его счёта в песочнице.
Хранилище — обычный JSON-файл, ключ — user_id.
"""

import json
import threading

from app import config

_lock = threading.Lock()


def _load():
    """Читает всё хранилище из файла."""
    if not config.MEMORY_FILE.exists():
        return {}
    with open(config.MEMORY_FILE, encoding="utf-8") as f:
        return json.load(f)


def _save(data):
    """Записывает хранилище в файл."""
    with open(config.MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_profile(user_id):
    """Возвращает профиль пользователя: {"facts": [...], "account_id": str | None}."""
    with _lock:
        profile = _load().get(user_id, {})
    return {"facts": profile.get("facts", []), "account_id": profile.get("account_id")}


def add_fact(user_id, fact):
    """Добавляет факт о пользователе, если такого ещё нет."""
    with _lock:
        data = _load()
        profile = data.setdefault(user_id, {"facts": [], "account_id": None})
        if fact not in profile["facts"]:
            profile["facts"].append(fact)
        _save(data)


def set_account(user_id, account_id):
    """Запоминает id счёта песочницы пользователя."""
    with _lock:
        data = _load()
        data.setdefault(user_id, {"facts": [], "account_id": None})["account_id"] = account_id
        _save(data)


def clear_profile(user_id):
    """Удаляет все сохранённые сведения о пользователе."""
    with _lock:
        data = _load()
        data.pop(user_id, None)
        _save(data)
