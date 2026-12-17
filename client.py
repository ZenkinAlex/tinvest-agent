"""Консольный клиент для общения с агентом через API.

Запуск (сервер должен быть запущен):
    python client.py --user ivan
Команды: /new - новый диалог, /memory - что агент помнит обо мне, /exit - выход.
"""

import argparse

import requests


def main():
    """Цикл чтения сообщений из консоли и отправки их на сервер."""
    parser = argparse.ArgumentParser(description="Чат с инвест-агентом")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--user", default="demo", help="ID пользователя")
    parser.add_argument("--thread", default=None, help="ID диалога, чтобы продолжить старый")
    args = parser.parse_args()

    thread_id = args.thread
    print("Инвест-ассистент (песочница Т-Инвестиций). /new, /memory, /exit\n")

    while True:
        try:
            text = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/new":
            thread_id = None
            print("-- начат новый диалог --\n")
            continue
        if text == "/memory":
            print(requests.get(f"{args.url}/memory/{args.user}", timeout=30).json(), "\n")
            continue

        resp = requests.post(
            f"{args.url}/chat",
            json={"user_id": args.user, "thread_id": thread_id, "message": text},
            timeout=300,
        )
        if resp.status_code != 200:
            print(f"[ошибка {resp.status_code}] {resp.text}\n")
            continue
        data = resp.json()
        thread_id = data["thread_id"]

        meta = f"ветка: {data['route']}"
        if data["tool_trace"]:
            meta += " | инструменты: " + ", ".join(data["tool_trace"])
        print(f"  [{meta}]")
        print(f"Агент: {data['answer']}\n")


if __name__ == "__main__":
    main()
