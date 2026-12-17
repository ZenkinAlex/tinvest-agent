"""Проверка настроек перед запуском: доступны ли GigaChat и T-Invest API.

Запуск: python check_setup.py
"""

from app import config
from app.llm import get_client
from app.tinvest_api import TInvestClient


def check_llm():
    """Выводит доступные модели GigaChat и делает тестовый запрос к выбранной модели."""
    client = get_client()
    models = [m.id for m in client.models.list().data if "giga" in m.id.lower()]
    print("Доступные модели GigaChat:", models)
    print("Выбрана модель:", config.LLM_MODEL)
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": "Ответь одним словом: работаешь?"}],
    )
    print("Ответ модели:", resp.choices[0].message.content)


def check_tinvest():
    """Ищет акцию Сбербанка и запрашивает её последнюю цену."""
    api = TInvestClient()
    info = api.resolve("SBER")
    print("Найден инструмент:", info)
    print("Последняя цена SBER:", api.get_last_price(info["uid"]))
    print("Счета в песочнице:", api.list_accounts())


def check_mcp():
    """Подключается к MCP-серверу Т-Инвестиций и выводит список инструментов."""
    from app.mcp_tools import DEFAULT_WHITELIST, is_read_only, list_server_tools

    tools = list_server_tools()
    print(f"Инструментов на сервере: {len(tools)}")
    for t in tools:
        if not is_read_only(t):
            mark = "ЗАБЛОКИРОВАН (меняет счёт)"
        elif t.name in DEFAULT_WHITELIST:
            mark = "отдаётся агенту"
        else:
            mark = "чтение, не используется"
        print(f"  {t.name:<40} {mark}")


if __name__ == "__main__":
    checks = [("GigaChat", check_llm), ("T-Invest API (REST)", check_tinvest), ("T-Invest MCP", check_mcp)]
    for name, func in checks:
        print(f"\n=== {name} ===")
        try:
            func()
            print("OK")
        except Exception as exc:  # noqa: BLE001
            print(f"ОШИБКА: {type(exc).__name__}: {exc}")
