"""Инструменты из официального MCP-сервера Т-Инвестиций.

Документация: https://developer.tbank.ru/invest/mcp
Сервер работает по протоколу Streamable HTTP, авторизация - тот же токен,
что и для T-Invest API (заголовок Authorization: Bearer <token>).

Как это работает (лекция 8, протокол MCP):
1. Агент (MCP-клиент) запрашивает у сервера список инструментов (list_tools).
2. Описания и JSON-схемы инструментов превращаются в tools для GigaChat.
3. Когда модель выбирает инструмент, клиент вызывает его на сервере (call_tool)
   и возвращает результат модели как наблюдение.

MCP-сервер умеет и торговать, но торговые инструменты здесь отфильтровываются:
сделки в нашем агенте проходят только через ветку графа с подтверждением пользователя.
"""

import asyncio
import json
import logging
import re

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from app import config
from app.certs import ssl_context
from app.tools import Tool

logger = logging.getLogger(__name__)

# Инструменты, которые меняют счёт или данные пользователя: модели их не отдаём никогда
WRITE_PREFIXES = ("create", "delete", "edit", "cancel", "replace", "open", "close", "deposit",
                  "post", "transfer", "pay", "withdraw", "rebalance")
WRITE_PATTERN = re.compile(r"^(invest_)?(" + "|".join(WRITE_PREFIXES) + ")", re.IGNORECASE)

# Сервер отдаёт около 70 инструментов. Все сразу в промпт не помещаем (это тысячи токенов),
# а берём набор, нужный нашему агенту: котировки, аналитика, новости и портфель.
DEFAULT_WHITELIST = [
    "invest_find_instrument",
    "invest_get_share",
    "invest_get_market_values",
    "invest_get_candles",
    "invest_get_last_trades",
    "invest_get_orderbook",
    "invest_get_tech_analysis",
    "invest_get_forecast",
    "invest_get_share_dividends",
    "invest_get_asset_fundamentals",
    "invest_get_news",
    "invest_get_trading_schedule",
    "invest_list_accounts",
    "invest_get_portfolio",
    "invest_get_positions",
    "invest_get_operations",
    "invest_get_max_lots",
]


def _http_client():
    """HTTP-клиент с токеном, увеличенным таймаутом и сертификатами для *.tbank.ru."""
    return httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {config.TINVEST_TOKEN}"},
        timeout=httpx2.Timeout(180.0, read=180.0),
        verify=ssl_context(),
    )


async def _with_session(action):
    """Открывает MCP-сессию, выполняет action(session) и закрывает соединение."""
    async with _http_client() as client:
        async with streamable_http_client(config.TINVEST_MCP_URL, http_client=client) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await action(session)


def _attr(obj, *names, default=None):
    """Берёт первый существующий атрибут (имена полей отличаются в разных версиях SDK)."""
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def is_read_only(tool):
    """Решает, только ли читает инструмент данные (такой можно отдать модели).

    Сначала смотрим аннотации MCP (readOnlyHint / destructiveHint), если сервер их передал,
    затем название: инструменты create_*, cancel_*, replace_* и т.п. считаются изменяющими.
    """
    annotations = _attr(tool, "annotations")
    if annotations is not None:
        if _attr(annotations, "read_only_hint", "readOnlyHint") is False:
            return False
        if _attr(annotations, "destructive_hint", "destructiveHint") is True:
            return False
    return not WRITE_PATTERN.search(tool.name)


async def _list_tools(session):
    """Получает полный список инструментов сервера (с учётом пагинации)."""
    result = await session.list_tools()
    return list(result.tools)


def list_server_tools():
    """Возвращает все инструменты MCP-сервера (синхронная обёртка)."""
    return asyncio.run(_with_session(_list_tools))


def call_tool(name, arguments):
    """Вызывает инструмент на MCP-сервере и возвращает текст результата."""

    async def action(session):
        """Вызов инструмента внутри открытой MCP-сессии."""
        result = await session.call_tool(name, arguments)
        texts = [c.text for c in (_attr(result, "content", default=[]) or []) if getattr(c, "text", None)]
        text = "\n".join(texts)
        if not text:
            structured = _attr(result, "structured_content", "structuredContent")
            text = json.dumps(structured, ensure_ascii=False) if structured else ""
        if _attr(result, "is_error", "isError"):
            return {"error": text or "Ошибка MCP-инструмента"}
        # длинные ответы обрезаем, чтобы не переполнять контекст модели
        return text[:6000]

    return asyncio.run(_with_session(action))


class McpTool(Tool):
    """Инструмент, реализация которого находится на MCP-сервере."""

    def __init__(self, name, description, input_schema):
        """Сохраняет описание инструмента, полученное от сервера."""
        super().__init__(name=name, description=description, args_model=None, func=None)
        self.input_schema = input_schema or {"type": "object", "properties": {}}

    def openai_schema(self):
        """Описание инструмента для GigaChat берётся из JSON-схемы MCP-сервера."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description[:1000],
                "parameters": {
                    "type": "object",
                    "properties": self.input_schema.get("properties", {}),
                    "required": self.input_schema.get("required", []),
                },
            },
        }

    def run(self, arguments):
        """Вызывает инструмент на сервере; ошибки возвращаются модели как наблюдение."""
        try:
            return call_tool(self.name, arguments)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}


_cache = None


def build_mcp_tools():
    """Загружает с сервера инструменты для чтения и превращает их в объекты Tool.

    Берутся инструменты из белого списка (MCP_TOOLS в .env или DEFAULT_WHITELIST),
    и только те, что прошли проверку is_read_only. Список кэшируется: сервер
    опрашивается один раз за время работы приложения.
    """
    global _cache
    if _cache is None:
        whitelist = [n.strip() for n in config.MCP_TOOLS.split(",") if n.strip()] or DEFAULT_WHITELIST
        server_tools = {t.name: t for t in list_server_tools()}
        selected = [server_tools[n] for n in whitelist if n in server_tools and is_read_only(server_tools[n])]
        logger.info("MCP: на сервере %d инструментов, агенту отданы %d: %s",
                    len(server_tools), len(selected), [t.name for t in selected])
        _cache = [
            McpTool(t.name, t.description or "", _attr(t, "input_schema", "inputSchema"))
            for t in selected
        ]
    return _cache
