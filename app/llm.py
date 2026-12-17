"""Обращение к GigaChat: обычные ответы, структурная генерация и агентный цикл."""

import json
import logging

from openai import OpenAI

from app import config

logger = logging.getLogger(__name__)

_client = None


def get_client() -> OpenAI:
    """Возвращает (лениво создаёт) OpenAI-клиент, настроенный на GigaChat."""
    global _client
    if _client is None:
        _client = OpenAI(api_key=config.GIGACHAT_KEY, base_url=config.LLM_BASE_URL)
    return _client


def llm_call(dialog, structure=None, model=None, temperature=0.0):
    """Вызывает LLM и возвращает ответ.

    Args:
        dialog: список сообщений в формате [{"role": ..., "content": ...}].
        structure: pydantic-модель ответа. Если задана, ответ возвращается как dict
            (структура навязывается через принудительный вызов функции llm_answer).
        model: название модели, по умолчанию берётся из настроек.
        temperature: температура генерации.

    Returns:
        str, если structure не задана, иначе dict с полями модели.
    """
    request_params = {
        "model": model or config.LLM_MODEL,
        "messages": dialog,
        "temperature": temperature,
        "max_tokens": 1024,
    }

    if structure is not None:
        schema = structure.model_json_schema()
        request_params["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "llm_answer",
                    "description": "Используй эту функцию для формирования ответа пользователю",
                    "parameters": {
                        "type": schema["type"],
                        "properties": schema["properties"],
                        "required": schema.get("required", []),
                    },
                },
            }
        ]
        request_params["tool_choice"] = {
            "type": "function",
            "function": {"name": "llm_answer"},
        }

    last_error = None
    for _ in range(2):  # одна повторная попытка, если модель нарушила формат
        response = get_client().chat.completions.create(**request_params)
        choice = response.choices[0]

        if structure is None:
            return choice.message.content

        tool_calls = choice.message.tool_calls or []
        answer_call = next((c for c in tool_calls if c.function.name == "llm_answer"), None)
        if answer_call is not None:
            raw = answer_call.function.arguments
        else:
            # некоторые модели GigaChat иногда возвращают JSON обычным текстом вместо вызова функции
            raw = extract_json(choice.message.content)
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
            # валидируем ответ pydantic-моделью, чтобы узлы графа получали корректные типы
            return structure.model_validate(data).model_dump()
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Ответ модели не соответствует схеме %s: %r", structure.__name__, choice.message.content)

    raise RuntimeError(f"Модель не вернула ответ в формате {structure.__name__}: {last_error}")


def extract_json(text):
    """Достаёт JSON-объект из текста ответа (в том числе из блока ```json ... ```)."""
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    return text[start:end + 1]


def run_agent_loop(messages, tools, max_steps=6, model=None):
    """Агентный цикл с инструментами (ReAct): LLM -> инструмент -> LLM -> ...

    Args:
        messages: начальный диалог (system + история + запрос пользователя).
        tools: список объектов Tool (см. app/tools.py).
        max_steps: ограничение на число обращений к LLM, чтобы цикл не стал бесконечным.
        model: название модели.

    Returns:
        Кортеж (итоговый ответ модели, список строк с трассировкой вызовов инструментов).
    """
    tools_by_name = {t.name: t for t in tools}
    tool_schemas = [t.openai_schema() for t in tools]
    messages = list(messages)
    trace = []

    for _ in range(max_steps):
        response = get_client().chat.completions.create(
            model=model or config.LLM_MODEL,
            messages=messages,
            temperature=0.0,
            tools=tool_schemas,
        )
        message = response.choices[0].message

        if not message.tool_calls:
            return message.content, trace

        messages.append(message)
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}

            tool = tools_by_name.get(name)
            if tool is None:
                result = {"error": f"Инструмент {name} не найден"}
            else:
                result = tool.run(arguments)

            logger.info("tool %s(%s) -> %s", name, arguments, str(result)[:200])
            trace.append(f"{name}({json.dumps(arguments, ensure_ascii=False)})")
            tool_message = {
                "role": "tool",
                "content": json.dumps({"result": result}, ensure_ascii=False),
            }
            if tool_call.id:
                tool_message["tool_call_id"] = tool_call.id
            messages.append(tool_message)

    return "Не удалось завершить запрос за отведённое число шагов, попробуйте сформулировать его проще.", trace
