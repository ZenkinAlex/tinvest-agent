"""FastAPI-сервер агента.

Запуск:  uvicorn app.server:app --port 8000
Документация API (Swagger): http://127.0.0.1:8000/docs
"""

import logging
import uuid
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from app import memory
from app.graph import build_graph, make_sqlite_checkpointer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="T-Invest Sandbox Agent",
    description="LLM-агент на GigaChat + LangGraph для работы с песочницей Т-Инвестиций",
    version="1.0.0",
)

graph = build_graph(checkpointer=make_sqlite_checkpointer())


# ------------------------------------------------------------------ схемы запросов/ответов
class ChatRequest(BaseModel):
    """Сообщение пользователя."""

    user_id: str = Field(default="demo", description="ID пользователя (ключ долгосрочной памяти)")
    thread_id: Optional[str] = Field(default=None, description="ID диалога; если пустой - создаётся новый")
    message: str = Field(description="Текст сообщения")


class ConfirmRequest(BaseModel):
    """Ответ пользователя на запрос подтверждения сделки."""

    thread_id: str
    answer: str = Field(description="«да» или «нет»")


class ChatResponse(BaseModel):
    """Ответ агента."""

    thread_id: str
    answer: str
    route: Optional[str] = None
    tool_trace: List[str] = []
    awaiting_confirmation: bool = False


# ------------------------------------------------------------------ логика
def _config(thread_id):
    """Конфиг запуска графа: thread_id определяет, какое состояние продолжать."""
    return {"configurable": {"thread_id": thread_id}}


def _pending_question(thread_id):
    """Возвращает текст вопроса, если граф в этом диалоге остановлен на interrupt, иначе None."""
    snapshot = graph.get_state(_config(thread_id))
    for task in snapshot.tasks:
        for intr in task.interrupts:
            return intr.value.get("question") if isinstance(intr.value, dict) else str(intr.value)
    return None


def _build_response(thread_id):
    """Формирует ответ API по текущему состоянию графа."""
    question = _pending_question(thread_id)
    values = graph.get_state(_config(thread_id)).values
    if question:
        return ChatResponse(
            thread_id=thread_id,
            answer=question,
            route=values.get("route"),
            tool_trace=values.get("tool_trace", []),
            awaiting_confirmation=True,
        )
    return ChatResponse(
        thread_id=thread_id,
        answer=values.get("answer", ""),
        route=values.get("route"),
        tool_trace=values.get("tool_trace", []),
    )


def _resume(thread_id, answer):
    """Продолжает граф, остановленный на подтверждении сделки."""
    graph.invoke(Command(resume=answer), _config(thread_id))
    return _build_response(thread_id)


# ------------------------------------------------------------------ эндпоинты
@app.get("/", include_in_schema=False)
def root():
    """Перенаправляет с корня сайта на Swagger-документацию."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    """Проверка, что сервер запущен."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Отправить сообщение агенту.

    Если в диалоге ждёт подтверждения сделка, сообщение считается ответом «да/нет».
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    try:
        if _pending_question(thread_id):
            return _resume(thread_id, req.message)

        initial = {
            "user_id": req.user_id,
            "user_input": req.message,
            "messages": [{"role": "user", "content": req.message}],
            # сбрасываем поля, относящиеся к предыдущему шагу
            "route": "",
            "clarification_question": "",
            "trade": {},
            "trade_confirmed": False,
            "tool_trace": [],
            "answer": "",
        }
        graph.invoke(initial, _config(thread_id))
        return _build_response(thread_id)
    except Exception as exc:  # noqa: BLE001
        logging.exception("Ошибка обработки запроса")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/confirm", response_model=ChatResponse)
def confirm(req: ConfirmRequest):
    """Подтвердить или отклонить сделку, ожидающую подтверждения."""
    if not _pending_question(req.thread_id):
        raise HTTPException(status_code=400, detail="В этом диалоге нет сделки, ожидающей подтверждения")
    return _resume(req.thread_id, req.answer)


@app.get("/history/{thread_id}")
def history(thread_id: str):
    """История сообщений диалога (краткосрочная память)."""
    values = graph.get_state(_config(thread_id)).values
    return {"thread_id": thread_id, "messages": values.get("messages", [])}


@app.get("/memory/{user_id}")
def get_memory(user_id: str):
    """Долгосрочная память о пользователе: факты и счёт в песочнице."""
    return memory.get_profile(user_id)


@app.delete("/memory/{user_id}")
def delete_memory(user_id: str):
    """Очистить долгосрочную память о пользователе."""
    memory.clear_profile(user_id)
    return {"status": "deleted"}


@app.get("/graph")
def graph_schema():
    """Схема графа в формате Mermaid."""
    return {"mermaid": graph.get_graph().draw_mermaid()}
