"""Офлайн-тесты логики графа: LLM и T-Invest API заменены заглушками.

Проверяют, что роутинг ведёт в нужные ветки, состояние сохраняется между вызовами,
а сделка исполняется только после подтверждения.
Запуск: pytest -q
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app import config, graph as g, prompts


class FakeApi:
    """Заглушка T-Invest API."""

    def __init__(self):
        """Создаёт заглушку без заявок."""
        self.orders = []

    def open_account(self):
        """Возвращает фиксированный id счёта."""
        return "acc-1"

    def pay_in(self, account_id, amount):
        """Имитирует пополнение."""
        return amount

    def resolve(self, ticker):
        """Всегда находит акцию Сбера."""
        return {"uid": "uid-sber", "ticker": "SBER", "name": "Сбер Банк", "lot": 10, "currency": "rub"}

    def get_last_price(self, uid):
        """Фиксированная цена."""
        return 300.0

    def post_market_order(self, account_id, uid, lots, direction):
        """Запоминает заявку вместо отправки."""
        self.orders.append((account_id, uid, lots, direction))
        return {"status": "EXECUTION_REPORT_STATUS_FILL", "lots_executed": lots, "total_amount": 3000.0 * lots, "commission": 1.5}


def make_fake_llm(route):
    """Возвращает заглушку llm_call, которая всегда выбирает заданную ветку."""

    def fake_llm_call(dialog, structure=None, model=None, temperature=0.0):
        """Отвечает в зависимости от запрошенной схемы."""
        if structure is prompts.MemoryExtractionFormat:
            return {"there_is_a_fact_to_remember": True, "fact_to_remember": "Пользователь интересуется банками"}
        if structure is prompts.RouterFormat:
            return {"route": route, "clarification_question": "Что именно?"}
        if structure is prompts.TradeFormat:
            return {"direction": "buy", "ticker": "SBER", "lots": 2, "is_complete": True, "missing": ""}
        if structure is prompts.SearchQueryFormat:
            return {"search_query": "Сбербанк России"}
        return f"ответ ветки {route}"

    return fake_llm_call


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Подменяет хранилище памяти, API и агентный цикл."""
    monkeypatch.setattr(config, "MEMORY_FILE", tmp_path / "memory.json")
    api = FakeApi()
    monkeypatch.setattr(g, "get_api", lambda: api)
    monkeypatch.setattr(g.llm, "run_agent_loop", lambda messages, tools, **kw: ("ответ агентного цикла", ["get_price(SBER)"]))
    monkeypatch.setattr(g, "search_wikipedia", lambda q: "Сбербанк — крупнейший банк России.")
    return api


def run(graph, text, thread="t1"):
    """Один шаг диалога."""
    cfg = {"configurable": {"thread_id": thread}}
    state = {"user_id": "u1", "user_input": text, "messages": [{"role": "user", "content": text}],
             "trade": {}, "tool_trace": [], "answer": "", "route": ""}
    return graph.invoke(state, cfg)


@pytest.mark.parametrize("route,expected", [
    ("market", "ответ агентного цикла"),
    ("portfolio", "ответ агентного цикла"),
    ("research", "ответ ветки research"),
    ("chitchat", "ответ ветки chitchat"),
    ("clarify", "Что именно?"),
])
def test_routes(env, monkeypatch, route, expected):
    """Каждая ветка роутера доступна и формирует ответ."""
    monkeypatch.setattr(g.llm, "llm_call", make_fake_llm(route))
    graph = g.build_graph(checkpointer=InMemorySaver())
    result = run(graph, "тестовый запрос")
    assert result["route"] == route
    assert result["answer"] == expected


def test_history_and_long_term_memory(env, monkeypatch):
    """История живёт в рамках thread_id, факты - между диалогами."""
    monkeypatch.setattr(g.llm, "llm_call", make_fake_llm("chitchat"))
    graph = g.build_graph(checkpointer=InMemorySaver())
    run(graph, "привет")
    result = run(graph, "как дела?")
    # 2 сообщения пользователя + 2 ответа сохранены в одном thread_id
    assert len(result["messages"]) == 4
    assert "Пользователь интересуется банками" in g.memory.get_profile("u1")["facts"]
    # новый диалог - история пустая, но долгосрочная память на месте
    result = run(graph, "привет", thread="t2")
    assert len(result["messages"]) == 2
    assert g.memory.get_profile("u1")["facts"]


def test_trade_requires_confirmation(env, monkeypatch):
    """Заявка выставляется только после ответа «да»."""
    monkeypatch.setattr(g.llm, "llm_call", make_fake_llm("trade"))
    graph = g.build_graph(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}}

    run(graph, "купи 2 лота сбера")
    snapshot = graph.get_state(cfg)
    assert snapshot.next == ("trade_confirm",)
    assert env.orders == []  # до подтверждения заявок нет

    result = graph.invoke(Command(resume="да"), cfg)
    assert env.orders == [("acc-1", "uid-sber", 2, "buy")]
    assert "Куплено" in result["answer"]


def test_trade_cancel(env, monkeypatch):
    """При ответе «нет» заявка не выставляется."""
    monkeypatch.setattr(g.llm, "llm_call", make_fake_llm("trade"))
    graph = g.build_graph(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}}
    run(graph, "купи 2 лота сбера")
    result = graph.invoke(Command(resume="нет"), cfg)
    assert env.orders == []
    assert "отменена" in result["answer"]
