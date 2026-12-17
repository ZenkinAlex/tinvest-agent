"""Инструменты, которые LLM может вызывать в агентном цикле.

Каждый инструмент состоит из двух частей (как на занятии 2):
- текстовое описание и схема аргументов (pydantic-модель) — уходят в промпт LLM;
- реализация — python-функция, которая обращается к T-Invest API.

Важно: инструмента «купить/продать» здесь нет. Сделки проходят только через
отдельную ветку графа с подтверждением пользователя, поэтому LLM технически
не может совершить сделку сама.
"""

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, Field

from app.tinvest_api import TInvestError, get_api


@dataclass
class Tool:
    """Инструмент для LLM: имя, описание, схема аргументов и реализация."""

    name: str
    description: str
    args_model: type
    func: Callable

    def openai_schema(self):
        """Возвращает описание инструмента в формате tools OpenAI-совместимого API."""
        schema = self.args_model.model_json_schema()
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": schema.get("properties", {}),
                    "required": schema.get("required", []),
                },
            },
        }

    def run(self, arguments):
        """Проверяет аргументы схемой и вызывает реализацию.

        Ошибки не пробрасываются наружу, а возвращаются модели как наблюдение,
        чтобы она могла поправить аргументы или сообщить о проблеме.
        """
        try:
            args = self.args_model.model_validate(arguments)
            return self.func(**args.model_dump())
        except TInvestError as exc:
            return {"error": str(exc)}
        except Exception as exc:  # noqa: BLE001 — модель должна увидеть любую ошибку
            return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------- схемы аргументов
class FindInstrumentArgs(BaseModel):
    """Аргументы поиска инструмента."""

    query: str = Field(description="Тикер или название компании, например 'SBER' или 'Яндекс'")


class TickerArgs(BaseModel):
    """Аргументы инструментов, которым нужен только тикер."""

    ticker: str = Field(description="Тикер бумаги, например 'SBER', 'GAZP', 'YDEX'")


class PriceHistoryArgs(BaseModel):
    """Аргументы запроса динамики цены."""

    ticker: str = Field(description="Тикер бумаги, например 'SBER'")
    days: int = Field(default=30, description="За сколько последних дней нужна динамика (от 2 до 365)")


class EmptyArgs(BaseModel):
    """Инструмент без аргументов."""


class PayInArgs(BaseModel):
    """Аргументы пополнения счёта."""

    amount: float = Field(description="Сумма пополнения в рублях")


# ---------------------------------------------------------------- реализации
def find_instrument(query):
    """Ищет бумаги по тикеру или названию."""
    found = get_api().find_instrument(query)
    return found or {"error": f"По запросу «{query}» ничего не найдено"}


def get_price(ticker):
    """Возвращает текущую цену бумаги, лотность и стоимость одного лота."""
    api = get_api()
    info = api.resolve(ticker)
    price = api.get_last_price(info["uid"])
    return {
        "ticker": info["ticker"],
        "name": info["name"],
        "price": price,
        "currency": info["currency"],
        "lot": info["lot"],
        "lot_price": round(price * info["lot"], 2),
    }


def get_price_history(ticker, days=30):
    """Считает динамику цены за период по дневным свечам."""
    api = get_api()
    days = max(2, min(int(days), 365))
    info = api.resolve(ticker)
    candles = api.get_daily_candles(info["uid"], days=days)
    if not candles:
        return {"error": "Нет свечей за выбранный период"}
    first, last = candles[0], candles[-1]
    change = (last["close"] - first["open"]) / first["open"] * 100 if first["open"] else 0.0
    return {
        "ticker": info["ticker"],
        "period": f"{first['date']} — {last['date']}",
        "open_first_day": first["open"],
        "close_last_day": last["close"],
        "change_percent": round(change, 2),
        "max": max(c["high"] for c in candles),
        "min": min(c["low"] for c in candles),
        "trading_days": len(candles),
    }


def build_market_tools():
    """Инструменты рыночных данных (только чтение)."""
    return [
        Tool(
            "find_instrument",
            "Ищет ценные бумаги по тикеру или названию компании. Используй, если не знаешь тикер.",
            FindInstrumentArgs,
            find_instrument,
        ),
        Tool(
            "get_price",
            "Возвращает текущую (последнюю) цену бумаги, размер лота и стоимость одного лота.",
            TickerArgs,
            get_price,
        ),
        Tool(
            "get_price_history",
            "Возвращает динамику цены бумаги за последние N дней: изменение в %, минимум и максимум.",
            PriceHistoryArgs,
            get_price_history,
        ),
    ]


def build_portfolio_tools(account_id):
    """Инструменты для работы со счётом пользователя в песочнице.

    account_id подставляется в замыкания, поэтому LLM не может обратиться
    к чужому счёту — у неё просто нет такого параметра.
    """

    def get_portfolio():
        """Портфель пользователя."""
        return get_api().get_portfolio(account_id)

    def pay_in(amount):
        """Пополнение счёта пользователя с проверкой суммы."""
        # в песочнице можно пополнять только на положительную сумму, лимит - 30 млн рублей
        if amount <= 0 or amount > 30_000_000:
            return {"error": "Сумма пополнения должна быть от 1 до 30 000 000 рублей"}
        balance = get_api().pay_in(account_id, amount)
        return {"status": "ok", "new_cash_balance_rub": balance}

    return build_market_tools() + [
        Tool(
            "get_portfolio",
            "Возвращает портфель пользователя в песочнице: общую стоимость, свободные рубли и позиции.",
            EmptyArgs,
            get_portfolio,
        ),
        Tool(
            "pay_in",
            "Пополняет счёт пользователя в песочнице виртуальными рублями.",
            PayInArgs,
            pay_in,
        ),
    ]
