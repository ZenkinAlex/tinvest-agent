"""Граф агента на LangGraph.

Схема:
    START -> memory -> router -> одна из веток:
        market     -> агентный цикл с инструментами котировок
        portfolio  -> агентный цикл с инструментами счёта песочницы
        research   -> поиск в Википедии + ответ
        chitchat   -> разговор / отказ от нерелевантных тем
        clarify    -> уточняющий вопрос
        trade      -> trade_parse -> trade_confirm (interrupt, ждём «да/нет»)
                                      -> trade_execute | trade_cancel
    все ветки -> finalize -> END

Состояние диалога сохраняется чекпоинтером (SQLite) по thread_id.
"""

import logging
import sqlite3
from typing import Annotated, List

import wikipedia
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from typing_extensions import TypedDict

from app import config, llm, memory, prompts
from app.tinvest_api import TInvestError, get_api
from app.tools import build_market_tools, build_portfolio_tools

logger = logging.getLogger(__name__)


# ====================================================================== состояние
def messages_reducer(old_value, update):
    """Редьюсер истории: новые сообщения дописываются в конец, а не заменяют старые."""
    return (old_value or []) + (update or [])


class AgentState(TypedDict, total=False):
    """Состояние агента.

    Поля:
        user_id: идентификатор пользователя (ключ долгосрочной памяти).
        user_input: текущее сообщение пользователя.
        messages: история диалога [{"role", "content"}] - краткосрочная память.
        route: ветка, выбранная роутером.
        clarification_question: уточняющий вопрос от роутера.
        trade: параметры подготовленной сделки.
        trade_confirmed: подтвердил ли пользователь сделку.
        tool_trace: какие инструменты вызывались на этом шаге.
        answer: ответ пользователю на текущем шаге.
    """

    user_id: str
    user_input: str
    messages: Annotated[List[dict], messages_reducer]
    route: str
    clarification_question: str
    trade: dict
    trade_confirmed: bool
    tool_trace: List[str]
    answer: str


# ====================================================================== помощники
def history_messages(state):
    """Последние сообщения диалога без текущего сообщения пользователя."""
    return state.get("messages", [])[:-1][-config.HISTORY_WINDOW:]


def history_text(state):
    """История диалога в виде текста для вставки в промпт."""
    lines = []
    for m in history_messages(state):
        who = "Пользователь" if m["role"] == "user" else "Ассистент"
        lines.append(f"{who}: {m['content']}")
    return "\n".join(lines) or "(история пуста)"


def facts_text(user_id):
    """Факты о пользователе из долгосрочной памяти в виде списка."""
    facts = memory.get_profile(user_id)["facts"]
    return "\n".join(f"- {f}" for f in facts) or "- пока ничего не известно"


def ensure_account(user_id):
    """Возвращает id счёта пользователя в песочнице, при первом обращении открывает счёт.

    Новый счёт сразу пополняется на 100 000 виртуальных рублей, чтобы можно было торговать.
    """
    account_id = memory.get_profile(user_id)["account_id"]
    if account_id:
        return account_id
    api = get_api()
    account_id = api.open_account()
    api.pay_in(account_id, 100_000)
    memory.set_account(user_id, account_id)
    logger.info("Открыт счёт песочницы %s для пользователя %s", account_id, user_id)
    return account_id


def select_tools(account_id=None):
    """Выбирает набор инструментов для агентного цикла.

    TOOLS_BACKEND=rest - собственные инструменты поверх REST API (app/tools.py);
    TOOLS_BACKEND=mcp  - инструменты для чтения с официального MCP-сервера Т-Инвестиций.
    В режиме MCP пополнение счёта всё равно идёт через REST (на сервере MCP оно отфильтровано).
    Если MCP-сервер недоступен, агент переключается на REST-инструменты.
    """
    rest_tools = build_portfolio_tools(account_id) if account_id else build_market_tools()
    if config.TOOLS_BACKEND != "mcp":
        return rest_tools
    try:
        from app.mcp_tools import build_mcp_tools

        tools = list(build_mcp_tools())
    except Exception as exc:  # noqa: BLE001
        logger.warning("MCP недоступен (%s), используем REST-инструменты", exc)
        return rest_tools
    if account_id:
        tools += [t for t in rest_tools if t.name == "pay_in"]
    return tools


def is_yes(text):
    """Проверяет, что ответ пользователя - согласие."""
    text = (text or "").strip().lower()
    return text.startswith(("да", "yes", "ок", "ok", "подтвержда", "давай", "конечно", "ага", "+"))


# ====================================================================== узлы
def memory_node(state):
    """Извлекает из сообщения важный факт о пользователе и сохраняет его в долгосрочную память."""
    prompt = prompts.memory_extraction_prompt.format(user_text=state["user_input"])
    try:
        result = llm.llm_call([{"role": "user", "content": prompt}], structure=prompts.MemoryExtractionFormat)
    except Exception as exc:  # noqa: BLE001 — сбой памяти не должен ронять диалог
        logger.warning("memory_node: %s", exc)
        return {}
    if result["there_is_a_fact_to_remember"] and result["fact_to_remember"].strip():
        memory.add_fact(state["user_id"], result["fact_to_remember"].strip())
        logger.info("Сохранён факт: %s", result["fact_to_remember"])
    return {}


def router_node(state):
    """Определяет ветку обработки запроса (динамический роутинг)."""
    if not state["user_input"].strip():
        return {"route": "clarify", "clarification_question": "Напишите, пожалуйста, что вы хотите сделать."}
    prompt = prompts.router_prompt.format(history=history_text(state), user_text=state["user_input"])
    try:
        result = llm.llm_call([{"role": "user", "content": prompt}], structure=prompts.RouterFormat)
    except Exception as exc:  # noqa: BLE001
        logger.warning("router_node: %s", exc)
        return {"route": "chitchat"}
    return {"route": result["route"], "clarification_question": result.get("clarification_question", "")}


def route_after_router(state):
    """Функция условного перехода после роутера."""
    route = state.get("route", "chitchat")
    return route if route in prompts.ROUTES else "chitchat"


def _agent_dialog(state, system_prompt):
    """Собирает диалог для агентного цикла: system + история + текущее сообщение."""
    return (
        [{"role": "system", "content": system_prompt}]
        + history_messages(state)
        + [{"role": "user", "content": state["user_input"]}]
    )


def market_node(state):
    """Ветка котировок: агентный цикл с инструментами рыночных данных."""
    system = prompts.agent_system_prompt.format(disclaimer=prompts.DISCLAIMER, user_facts=facts_text(state["user_id"]))
    answer, trace = llm.run_agent_loop(_agent_dialog(state, system), select_tools())
    return {"answer": answer, "tool_trace": trace}


def portfolio_node(state):
    """Ветка портфеля: агентный цикл с инструментами счёта пользователя."""
    try:
        account_id = ensure_account(state["user_id"])
    except TInvestError as exc:
        return {"answer": f"Не удалось открыть счёт в песочнице: {exc}"}
    system = prompts.agent_system_prompt.format(disclaimer=prompts.DISCLAIMER, user_facts=facts_text(state["user_id"]))
    system += f"\nID счёта пользователя в песочнице (accountId): {account_id}\n"
    answer, trace = llm.run_agent_loop(_agent_dialog(state, system), select_tools(account_id))
    return {"answer": answer, "tool_trace": trace}


def search_wikipedia(query):
    """Ищет статью в Википедии и возвращает краткое содержание со ссылкой (или пустую строку)."""
    wikipedia.set_lang(config.WIKI_LANG)
    try:
        titles = wikipedia.search(query, results=3)
        if not titles:
            return ""
        page = wikipedia.page(titles[0], auto_suggest=False)
        return f"{page.summary[:2500]}\n\nИсточник: {page.url}"
    except Exception as exc:  # noqa: BLE001 — неоднозначность, сеть и т.п.
        logger.warning("wikipedia: %s", exc)
        return ""


def research_node(state):
    """Ветка справки: LLM формирует запрос, ищем в Википедии, LLM отвечает по найденному."""
    query_prompt = prompts.search_query_prompt.format(history=history_text(state), user_text=state["user_input"])
    try:
        query = llm.llm_call([{"role": "user", "content": query_prompt}], structure=prompts.SearchQueryFormat)["search_query"]
    except Exception:  # noqa: BLE001
        query = state["user_input"]
    search_result = search_wikipedia(query) or "(ничего не найдено)"
    answer_prompt = prompts.research_answer_prompt.format(search_result=search_result, user_text=state["user_input"])
    answer = llm.llm_call([{"role": "user", "content": answer_prompt}])
    return {"answer": answer, "tool_trace": [f"wikipedia({query})"]}


def chitchat_node(state):
    """Ветка свободного общения и вежливого отказа от нерелевантных тем."""
    system = prompts.chitchat_system_prompt.format(user_facts=facts_text(state["user_id"]))
    answer = llm.llm_call(_agent_dialog(state, system), temperature=0.3)
    return {"answer": answer}


def clarify_node(state):
    """Ветка уточнения: возвращает пользователю уточняющий вопрос."""
    question = state.get("clarification_question") or "Уточните, пожалуйста, что именно вы хотите узнать или сделать?"
    return {"answer": question}


def trade_parse_node(state):
    """Разбирает торговое поручение и готовит сделку: находит бумагу и считает стоимость."""
    prompt = prompts.trade_parse_prompt.format(history=history_text(state), user_text=state["user_input"])
    try:
        parsed = llm.llm_call([{"role": "user", "content": prompt}], structure=prompts.TradeFormat)
    except Exception as exc:  # noqa: BLE001
        logger.warning("trade_parse_node: %s", exc)
        return {"trade": {}, "answer": "Не понял параметры сделки. Напишите, например: «купи 2 лота SBER»."}

    if not parsed["is_complete"] or not parsed["ticker"] or parsed["lots"] <= 0:
        return {"trade": {}, "answer": parsed["missing"] or "Уточните бумагу и количество лотов."}

    try:
        api = get_api()
        info = api.resolve(parsed["ticker"])
        price = api.get_last_price(info["uid"])
    except TInvestError as exc:
        return {"trade": {}, "answer": f"Не удалось подготовить сделку: {exc}"}

    lots = parsed["lots"]
    trade = {
        "direction": parsed["direction"],
        "uid": info["uid"],
        "ticker": info["ticker"],
        "name": info["name"],
        "lots": lots,
        "lot_size": info["lot"],
        "price": price,
        "estimated_total": round(price * info["lot"] * lots, 2),
    }
    return {"trade": trade, "tool_trace": [f"resolve({parsed['ticker']})", f"get_last_price({info['ticker']})"]}


def route_after_parse(state):
    """После разбора: если сделка подготовлена - к подтверждению, иначе - к ответу."""
    return "trade_confirm" if state.get("trade") else "finalize"


def trade_confirm_node(state):
    """Human-in-the-loop: приостанавливает граф и ждёт подтверждения сделки от пользователя."""
    t = state["trade"]
    action = "Купить" if t["direction"] == "buy" else "Продать"
    question = (
        f"{action} {t['lots']} лот(а) {t['ticker']} ({t['name']}), в лоте {t['lot_size']} шт., "
        f"по рыночной цене ~{t['price']} ₽? Ориентировочная сумма: {t['estimated_total']} ₽. "
        "Подтвердите: да / нет."
    )
    decision = interrupt({"question": question})
    return {"trade_confirmed": is_yes(str(decision))}


def route_after_confirm(state):
    """После подтверждения: исполнить или отменить сделку."""
    return "trade_execute" if state.get("trade_confirmed") else "trade_cancel"


def trade_execute_node(state):
    """Исполняет подтверждённую сделку рыночной заявкой в песочнице."""
    t = state["trade"]
    try:
        account_id = ensure_account(state["user_id"])
        result = get_api().post_market_order(account_id, t["uid"], t["lots"], t["direction"])
    except TInvestError as exc:
        text = f"Заявка не исполнена: {exc}"
        if "not available for trading" in str(exc):
            text = (
                f"Заявка не исполнена: сейчас по {t['ticker']} нет торгов. Рыночные заявки исполняются "
                "только во время торговой сессии Мосбиржи (основная сессия в будни днём, вечерняя - до 23:50 МСК). "
                "Попробуйте повторить в торговые часы."
            )
        return {"answer": text, "tool_trace": ["post_market_order -> error"]}
    action = "Куплено" if t["direction"] == "buy" else "Продано"
    answer = (
        f"{action}: {result['lots_executed']} лот(а) {t['ticker']} на сумму {result['total_amount']} ₽ "
        f"(комиссия {result['commission']} ₽). Статус заявки: {result['status']}."
    )
    return {"answer": answer, "tool_trace": [f"post_market_order({t['ticker']}, {t['lots']}, {t['direction']})"]}


def trade_cancel_node(state):
    """Отмена сделки, если пользователь не подтвердил её."""
    return {"answer": "Хорошо, сделка отменена."}


def finalize_node(state):
    """Сохраняет ответ ассистента в историю диалога."""
    answer = state.get("answer") or "Извините, не получилось сформировать ответ."
    return {"messages": [{"role": "assistant", "content": answer}], "answer": answer}


# ====================================================================== сборка графа
def build_graph(checkpointer=None):
    """Собирает и компилирует граф агента.

    Args:
        checkpointer: чекпоинтер LangGraph для сохранения состояния между вызовами.
    """
    graph = StateGraph(AgentState)

    graph.add_node("memory", memory_node)
    graph.add_node("router", router_node)
    graph.add_node("market", market_node)
    graph.add_node("portfolio", portfolio_node)
    graph.add_node("research", research_node)
    graph.add_node("chitchat", chitchat_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("trade_parse", trade_parse_node)
    graph.add_node("trade_confirm", trade_confirm_node)
    graph.add_node("trade_execute", trade_execute_node)
    graph.add_node("trade_cancel", trade_cancel_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "memory")
    graph.add_edge("memory", "router")
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "market": "market",
            "portfolio": "portfolio",
            "trade": "trade_parse",
            "research": "research",
            "chitchat": "chitchat",
            "clarify": "clarify",
        },
    )
    graph.add_conditional_edges(
        "trade_parse", route_after_parse, {"trade_confirm": "trade_confirm", "finalize": "finalize"}
    )
    graph.add_conditional_edges(
        "trade_confirm", route_after_confirm, {"trade_execute": "trade_execute", "trade_cancel": "trade_cancel"}
    )
    for node in ["market", "portfolio", "research", "chitchat", "clarify", "trade_execute", "trade_cancel"]:
        graph.add_edge(node, "finalize")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)


def make_sqlite_checkpointer(path=None):
    """Создаёт SQLite-чекпоинтер: состояние диалогов переживает перезапуск сервера."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(str(path or config.CHECKPOINTS_DB), check_same_thread=False)
    return SqliteSaver(conn)
