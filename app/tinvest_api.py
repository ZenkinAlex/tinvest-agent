"""Тонкая обёртка над REST-интерфейсом T-Invest API.

Документация: https://developer.tbank.ru/invest/api
Каждый метод API вызывается POST-запросом на адрес
{base_url}tinkoff.public.invest.api.contract.v1.{Service}/{Method}
с заголовком Authorization: Bearer <token>.
"""

import uuid
from datetime import datetime, timedelta, timezone

import requests

from app import config
from app.certs import ca_bundle_path

CONTRACT = "tinkoff.public.invest.api.contract.v1"


class TInvestError(Exception):
    """Ошибка при обращении к T-Invest API."""


def quotation_to_float(q):
    """Переводит Quotation/MoneyValue ({"units": "12", "nano": 500000000}) в float."""
    if not q:
        return 0.0
    return int(q.get("units", 0)) + int(q.get("nano", 0)) / 1e9


def float_to_quotation(value):
    """Переводит число в формат Quotation, который принимает API."""
    units = int(value)
    nano = int(round((value - units) * 1e9))
    return {"units": str(units), "nano": nano}


class TInvestClient:
    """Клиент для песочницы T-Invest API (котировки, инструменты, счёт, заявки)."""

    def __init__(self, token=None, base_url=None, timeout=15):
        """Создаёт клиента.

        Args:
            token: токен T-Invest API (для песочницы подходит любой токен).
            base_url: адрес REST API, по умолчанию песочница.
            timeout: таймаут HTTP-запроса в секундах.
        """
        self.token = token or config.TINVEST_TOKEN
        self.base_url = (base_url or config.TINVEST_BASE_URL).rstrip("/") + "/"
        self.timeout = timeout
        self.session = requests.Session()
        self.session.verify = ca_bundle_path()
        self._instrument_cache = {}

    # ------------------------------------------------------------------ base
    def _post(self, service, method, payload=None):
        """Выполняет вызов метода API и возвращает JSON-ответ.

        Raises:
            TInvestError: если API вернул ошибку или недоступен.
        """
        url = f"{self.base_url}{CONTRACT}.{service}/{method}"
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        try:
            resp = self.session.post(url, json=payload or {}, headers=headers, timeout=self.timeout)
        except requests.RequestException as exc:
            raise TInvestError(f"T-Invest API недоступен: {exc}") from exc
        if resp.status_code != 200:
            try:
                detail = resp.json().get("message", resp.text)
            except ValueError:
                detail = resp.text
            raise TInvestError(f"{service}/{method}: HTTP {resp.status_code}: {detail}")
        return resp.json()

    # ----------------------------------------------------------- instruments
    def find_instrument(self, query, limit=5):
        """Ищет инструменты по тикеру или названию.

        Возвращает только инструменты, доступные для торговли через API.
        Акции основного режима торгов Мосбиржи (TQBR) поднимаются наверх списка.
        """
        data = self._post(
            "InstrumentsService",
            "FindInstrument",
            {"query": query, "apiTradeAvailableFlag": True},
        )
        items = data.get("instruments", [])

        def rank(item):
            """Ключ сортировки: точное совпадение тикера, режим TQBR, акции."""
            exact = item.get("ticker", "").upper() == query.upper()
            return (not exact, item.get("classCode") != "TQBR", item.get("instrumentType") != "share")

        items.sort(key=rank)
        return [
            {
                "ticker": i.get("ticker"),
                "name": i.get("name"),
                "type": i.get("instrumentType"),
                "class_code": i.get("classCode"),
                "uid": i.get("uid"),
                "figi": i.get("figi"),
            }
            for i in items[:limit]
        ]

    def get_instrument(self, uid):
        """Возвращает подробности инструмента по uid (лотность, валюта, название)."""
        if uid in self._instrument_cache:
            return self._instrument_cache[uid]
        data = self._post(
            "InstrumentsService",
            "GetInstrumentBy",
            {"idType": "INSTRUMENT_ID_TYPE_UID", "id": uid},
        )
        inst = data.get("instrument", {})
        info = {
            "uid": uid,
            "ticker": inst.get("ticker"),
            "name": inst.get("name"),
            "lot": int(inst.get("lot", 1) or 1),
            "currency": inst.get("currency", "rub"),
            "type": inst.get("instrumentType"),
        }
        self._instrument_cache[uid] = info
        return info

    def resolve(self, ticker_or_name):
        """Находит самый подходящий инструмент по тикеру/названию и возвращает его детали."""
        found = self.find_instrument(ticker_or_name, limit=1)
        if not found:
            raise TInvestError(f"Инструмент «{ticker_or_name}» не найден")
        return self.get_instrument(found[0]["uid"])

    # ------------------------------------------------------------ market data
    def get_last_price(self, uid):
        """Возвращает последнюю цену одной бумаги (в валюте инструмента)."""
        data = self._post("MarketDataService", "GetLastPrices", {"instrumentId": [uid]})
        prices = data.get("lastPrices", [])
        if not prices:
            raise TInvestError("Нет данных о последней цене")
        return quotation_to_float(prices[0].get("price"))

    def get_daily_candles(self, uid, days=30):
        """Возвращает дневные свечи за последние days дней: список {date, open, close, high, low, volume}."""
        now = datetime.now(timezone.utc)
        data = self._post(
            "MarketDataService",
            "GetCandles",
            {
                "instrumentId": uid,
                "from": (now - timedelta(days=days)).isoformat(),
                "to": now.isoformat(),
                "interval": "CANDLE_INTERVAL_DAY",
            },
        )
        return [
            {
                "date": c.get("time", "")[:10],
                "open": quotation_to_float(c.get("open")),
                "close": quotation_to_float(c.get("close")),
                "high": quotation_to_float(c.get("high")),
                "low": quotation_to_float(c.get("low")),
                "volume": int(c.get("volume", 0)),
            }
            for c in data.get("candles", [])
        ]

    # --------------------------------------------------------------- sandbox
    def open_account(self):
        """Открывает новый счёт в песочнице и возвращает его id."""
        data = self._post("SandboxService", "OpenSandboxAccount", {"name": "llm-agent"})
        return data["accountId"]

    def list_accounts(self):
        """Возвращает список id открытых счетов песочницы."""
        data = self._post("SandboxService", "GetSandboxAccounts", {})
        return [a["id"] for a in data.get("accounts", [])]

    def pay_in(self, account_id, amount_rub):
        """Пополняет счёт песочницы виртуальными рублями, возвращает новый баланс."""
        money = float_to_quotation(amount_rub)
        data = self._post(
            "SandboxService",
            "SandboxPayIn",
            {"accountId": account_id, "amount": {"currency": "rub", **money}},
        )
        return quotation_to_float(data.get("balance"))

    def get_portfolio(self, account_id):
        """Возвращает портфель: общая стоимость, свободные рубли и список позиций."""
        data = self._post(
            "SandboxService",
            "GetSandboxPortfolio",
            {"accountId": account_id, "currency": "RUB"},
        )
        positions = []
        cash = 0.0
        for p in data.get("positions", []):
            if p.get("instrumentType") == "currency":
                cash += quotation_to_float(p.get("quantity"))
                continue
            uid = p.get("instrumentUid")
            info = self.get_instrument(uid) if uid else {}
            positions.append(
                {
                    "ticker": info.get("ticker"),
                    "name": info.get("name"),
                    "quantity": quotation_to_float(p.get("quantity")),
                    "avg_price": round(quotation_to_float(p.get("averagePositionPrice")), 2),
                    "current_price": round(quotation_to_float(p.get("currentPrice")), 2),
                    "expected_yield": round(quotation_to_float(p.get("expectedYield")), 2),
                }
            )
        return {
            "total_rub": round(quotation_to_float(data.get("totalAmountPortfolio")), 2),
            "cash_rub": round(cash, 2),
            "positions": positions,
        }

    def post_market_order(self, account_id, uid, lots, direction):
        """Выставляет рыночную заявку в песочнице.

        Args:
            account_id: id счёта песочницы.
            uid: uid инструмента.
            lots: количество лотов.
            direction: "buy" или "sell".

        Returns:
            dict со статусом исполнения, числом исполненных лотов и суммой сделки.
        """
        data = self._post(
            "SandboxService",
            "PostSandboxOrder",
            {
                "instrumentId": uid,
                "quantity": str(int(lots)),
                "direction": "ORDER_DIRECTION_BUY" if direction == "buy" else "ORDER_DIRECTION_SELL",
                "accountId": account_id,
                "orderType": "ORDER_TYPE_MARKET",
                "orderId": str(uuid.uuid4()),
            },
        )
        return {
            "status": data.get("executionReportStatus"),
            "lots_executed": int(data.get("lotsExecuted", 0)),
            "total_amount": round(quotation_to_float(data.get("totalOrderAmount")), 2),
            "commission": round(quotation_to_float(data.get("executedCommission")), 2),
        }


_api = None


def get_api():
    """Возвращает общий экземпляр клиента T-Invest API."""
    global _api
    if _api is None:
        _api = TInvestClient()
    return _api
