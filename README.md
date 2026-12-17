# Инвест-ассистент для песочницы Т-Инвестиций

Итоговый проект по курсу «Разработка ИИ-агентов».

LLM-агент на GigaChat и LangGraph, который работает с [T-Invest API](https://developer.tbank.ru/invest/api) в режиме песочницы (виртуальные деньги). Агент умеет:

- показывать текущие котировки и динамику цен акций Мосбиржи;
- показывать портфель и баланс, пополнять счёт виртуальными рублями;
- покупать и продавать бумаги, но только после подтверждения пользователем;
- рассказывать о компаниях и объяснять термины, используя поиск по Википедии;
- помнить историю диалога и факты о пользователе между сессиями.

**Скринкаст:** https://disk.yandex.ru/i/vPO6lhIRCnLQiw

## Соответствие критериям

| # | Критерий | Где реализовано |
|---|---|---|
| 1 | Агент основан на LLM GigaChat | `app/llm.py`: OpenAI-совместимый API Evolution Foundation Models, модель задаётся в `.env` (`LLM_MODEL`) |
| 2 | Агент реализован на LangGraph | `app/graph.py`: `StateGraph`, 12 узлов, условные переходы |
| 3 | Минимум 2 инструмента для обращения к внешнему API | `app/tools.py`: `find_instrument`, `get_price`, `get_price_history`, `get_portfolio`, `pay_in` (REST T-Invest API); либо инструменты официального MCP-сервера Т-Инвестиций (`app/mcp_tools.py`, режим `TOOLS_BACKEND=mcp`); сделки через `PostSandboxOrder`; поиск через Wikipedia API |
| 4 | Сохранение состояния диалога между вызовами | история диалога: чекпоинтер `SqliteSaver` по `thread_id` (переживает перезапуск сервера); долгосрочная память: факты о пользователе и id счёта в `data/memory.json` |
| 5 | Динамический роутинг, минимум 3 пути | LLM-роутер выбирает одну из 6 веток; в ветке сделки ещё 2 развилки (полные ли параметры, подтвердил ли пользователь) |
| 6 | Запуск через FastAPI | `app/server.py`: эндпоинты `/chat`, `/confirm`, `/history`, `/memory`, `/graph` |
| доп. 1 | Поиск в процессе работы | ветка `research`: LLM формирует запрос, поиск по Википедии, ответ по найденному со ссылкой на источник |
| доп. 2 | Замеры метрик качества | `eval/run_eval.py`: accuracy, precision/recall/F1, pass@k для роутера, точность разбора поручений; отчёт в `eval/results.md` |

## Архитектура

```mermaid
graph TD;
	__start__([START])
	memory(memory)
	router(router)
	market(market)
	portfolio(portfolio)
	research(research)
	chitchat(chitchat)
	clarify(clarify)
	trade_parse(trade_parse)
	trade_confirm(trade_confirm)
	trade_execute(trade_execute)
	trade_cancel(trade_cancel)
	finalize(finalize)
	__end__([END])
	__start__ --> memory;
	memory --> router;
	router -.-> market;
	router -.-> portfolio;
	router -.-> research;
	router -.-> chitchat;
	router -.-> clarify;
	router -.-> trade_parse;
	trade_parse -.-> trade_confirm;
	trade_parse -.-> finalize;
	trade_confirm -.-> trade_execute;
	trade_confirm -.-> trade_cancel;
	market --> finalize;
	portfolio --> finalize;
	research --> finalize;
	chitchat --> finalize;
	clarify --> finalize;
	trade_execute --> finalize;
	trade_cancel --> finalize;
	finalize --> __end__;
```

Как обрабатывается сообщение:

1. **memory** — LLM проверяет, есть ли в сообщении факт о пользователе (опыт, отношение к риску, интересы). Если есть, факт сохраняется в долгосрочную память и потом подставляется в системный промпт.
2. **router** — LLM со структурной генерацией выбирает ветку с учётом истории диалога (поэтому «а месяц назад?» после вопроса о Сбере уходит в котировки).
3. Ветки:
   - **market** — агентный цикл (ReAct) с инструментами котировок;
   - **portfolio** — агентный цикл с инструментами счёта. При первом обращении агент открывает пользователю счёт в песочнице и пополняет его на 100 000 ₽;
   - **research** — LLM формирует поисковый запрос, ищем статью в Википедии, LLM отвечает по найденному;
   - **chitchat** — общение и вежливый отказ от тем, не связанных с инвестициями;
   - **clarify** — уточняющий вопрос, если запрос непонятен;
   - **trade_parse → trade_confirm → trade_execute / trade_cancel** — разбор поручения, расчёт суммы, остановка графа через `interrupt()` до ответа пользователя «да/нет», затем исполнение рыночной заявки.
4. **finalize** — ответ записывается в историю диалога.

### Два источника инструментов: REST и MCP

Режим задаётся переменной `TOOLS_BACKEND` в `.env`:

- `rest` (по умолчанию): собственные инструменты из `app/tools.py`, каждый вызывает метод REST API песочницы;
- `mcp`: агент подключается как MCP-клиент к [официальному MCP-серверу Т-Инвестиций](https://developer.tbank.ru/invest/mcp) (`https://sandbox-invest-public-api.tbank.ru/mcp`, Streamable HTTP). Список инструментов он получает с сервера (`list_tools`), превращает их JSON-схемы в tools для GigaChat и вызывает через `call_tool`.

MCP-сервер умеет и торговать: выставлять и отменять заявки, пополнять счёт, проводить ребалансировку. Такие инструменты `app/mcp_tools.py` отфильтровывает по аннотациям (`readOnlyHint`, `destructiveHint`) и по названию, и модели они не передаются. Если MCP-сервер недоступен, агент автоматически переключается на REST-инструменты. Список инструментов сервера и пометку, какие заблокированы, выводит `python check_setup.py`.

У LLM в агентном цикле нет инструмента для сделок: купить или продать можно только через ветку с подтверждением. Так ограничение обеспечивается технически, а не только текстом промпта. Id счёта подставляется в инструменты кодом, поэтому модель не может обратиться к чужому счёту.

## Структура проекта

```
app/
  config.py        настройки из .env
  llm.py           вызов GigaChat, структурная генерация, агентный цикл
  tinvest_api.py   клиент REST API Т-Инвестиций (песочница)
  tools.py         инструменты для LLM (REST)
  mcp_tools.py     инструменты с MCP-сервера Т-Инвестиций
  certs.py         сертификаты для доменов *.tbank.ru
  memory.py        долгосрочная память пользователей
  prompts.py       промпты и pydantic-схемы ответов
  graph.py         граф LangGraph
  server.py        FastAPI-сервер
client.py          консольный клиент
check_setup.py     проверка доступа к GigaChat и T-Invest API
eval/              датасет и скрипт замера метрик
tests/             офлайн-тесты графа (с заглушками LLM и API)
```

## Запуск

Нужен Python 3.11+ (проверено на 3.13): этого требуют текущие версии LangGraph и FastAPI.

```bash
python3 -m venv .venv              # Windows: python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # заполнить GIGACHAT_KEY, LLM_MODEL, TINVEST_TOKEN
python check_setup.py              # проверить ключи
uvicorn app.server:app --port 8000
```

Swagger-документация: http://127.0.0.1:8000/docs

Токен T-Invest API выпускается в [личном кабинете Т-Инвестиций](https://www.tbank.ru/invest/settings/) (Настройки → Токены API). Для песочницы достаточно токена «Только чтение», реальные деньги не используются.

Если запросы к `*.tbank.ru` падают с ошибкой `CERTIFICATE_VERIFY_FAILED`, скачайте корневой сертификат Минцифры (Russian Trusted Root CA) с gosuslugi.ru/crt и укажите путь к нему в `TINVEST_CA_FILE`.

### Консольный клиент

В отдельном терминале:

```bash
python client.py --user ivan
```

Команды: `/new` — новый диалог, `/memory` — что агент помнит о пользователе, `/exit` — выход.

### Запросы к API

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "ivan", "message": "Сколько стоит Сбер?"}'
```

Ответ:

```json
{"thread_id": "…", "answer": "…", "route": "market", "tool_trace": ["get_price({\"ticker\": \"SBER\"})"], "awaiting_confirmation": false}
```

Чтобы продолжить диалог, передайте полученный `thread_id` в следующих запросах. Если `awaiting_confirmation = true`, агент ждёт подтверждения сделки: отправьте «да» или «нет» в `/chat` с тем же `thread_id` (или в `/confirm`).

| Метод | Путь | Назначение |
|---|---|---|
| POST | `/chat` | сообщение агенту |
| POST | `/confirm` | подтверждение / отмена сделки |
| GET | `/history/{thread_id}` | история диалога |
| GET | `/memory/{user_id}` | долгосрочная память о пользователе |
| DELETE | `/memory/{user_id}` | очистить память |
| GET | `/graph` | схема графа (Mermaid) |
| GET | `/health` | проверка работы сервера |

## Примеры сценариев

1. Котировки: «Сколько стоит Газпром?» → «А как он изменился за месяц?» (агент помнит, о какой бумаге речь).
2. Портфель: «Что у меня на счёте?», «Пополни счёт на 50 000».
3. Сделка: «Купи 2 лота Сбера» → агент показывает цену и сумму → «да» → заявка исполнена → «Покажи портфель».
4. Справка с поиском: «Чем занимается Северсталь?», «Что такое дивидендная доходность?».
5. Память: «Я начинающий инвестор, не люблю рисковать» → новый диалог (`/new`) → «Что мне посоветуешь?» — агент учитывает сохранённый факт.
6. Нерелевантный запрос: «Напиши стихотворение» → агент объясняет, чем может помочь.

## Метрики

```bash
python -m eval.run_eval --k 3
```

Скрипт прогоняет роутер на 36 размеченных запросах (по 6 на каждую ветку) по k раз и считает accuracy, precision / recall / F1 по веткам, macro-F1, pass@k и стабильность ответов. Отдельно проверяется, насколько верно извлекаются направление и количество лотов из торговых поручений. Результаты сохраняются в [`eval/results.md`](eval/results.md).

## Тесты

```bash
pytest -q
```

Тесты не обращаются к внешним сервисам: LLM и T-Invest API заменены заглушками. Проверяется, что каждая ветка роутера доступна, история сохраняется в рамках `thread_id`, долгосрочная память сохраняется между диалогами, а заявка выставляется только после подтверждения.
