"""Замер качества агента (опциональный критерий 2).

Что измеряется:
1. Роутер: accuracy, precision / recall / F1 по каждой ветке, матрица ошибок
   и pass@k - доля запросов, где правильная ветка выбрана хотя бы в одном из k запусков.
2. Разбор торговых поручений: доля поручений, где верно извлечены направление и количество лотов.

Запуск из корня проекта:
    python -m eval.run_eval --k 3
Результаты печатаются и сохраняются в eval/results.md.
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from app import graph as g, llm, prompts

EVAL_DIR = Path(__file__).resolve().parent

TRADE_CASES = [
    ("Купи 2 лота Сбербанка", "buy", 2),
    ("Продай 3 лота Газпрома", "sell", 3),
    ("Возьми 5 лотов LKOH", "buy", 5),
    ("Продай 1 лот MGNT", "sell", 1),
    ("Закупи 10 лотов Яндекса", "buy", 10),
    ("Хочу продать 4 лота Норникеля", "sell", 4),
]


def predict_route(text):
    """Вызывает узел роутера графа на одном сообщении без истории."""
    state = {"user_input": text, "messages": [{"role": "user", "content": text}]}
    return g.router_node(state)["route"]


def eval_router(k):
    """Считает метрики роутера на размеченном датасете."""
    dataset = json.loads((EVAL_DIR / "router_dataset.json").read_text(encoding="utf-8"))
    rows = []
    for item in dataset:
        preds = []
        for _ in range(k):
            try:
                preds.append(predict_route(item["text"]))
            except Exception as exc:  # noqa: BLE001
                preds.append(f"error:{type(exc).__name__}")
        rows.append({"text": item["text"], "true": item["route"], "preds": preds})
        print(f"{item['route']:>9} | {', '.join(preds):<40} | {item['text']}")

    # accuracy и метрики по классам считаем по первому запуску
    first = [(r["true"], r["preds"][0]) for r in rows]
    accuracy = sum(t == p for t, p in first) / len(first)
    pass_at_k = sum(r["true"] in r["preds"] for r in rows) / len(rows)
    stability = sum(len(set(r["preds"])) == 1 for r in rows) / len(rows)

    per_class = {}
    for cls in prompts.ROUTES:
        tp = sum(t == cls and p == cls for t, p in first)
        fp = sum(t != cls and p == cls for t, p in first)
        fn = sum(t == cls and p != cls for t, p in first)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[cls] = (precision, recall, f1, tp + fn)

    confusion = defaultdict(Counter)
    for t, p in first:
        confusion[t][p] += 1

    errors = [r for r in rows if r["preds"][0] != r["true"]]
    return {
        "n": len(rows),
        "accuracy": accuracy,
        "pass_at_k": pass_at_k,
        "stability": stability,
        "per_class": per_class,
        "confusion": confusion,
        "errors": errors,
    }


def eval_trade_parsing():
    """Проверяет, что из поручения верно извлекаются направление и количество лотов."""
    correct = 0
    details = []
    for text, direction, lots in TRADE_CASES:
        prompt = prompts.trade_parse_prompt.format(history="(история пуста)", user_text=text)
        try:
            res = llm.llm_call([{"role": "user", "content": prompt}], structure=prompts.TradeFormat)
            ok = res["direction"] == direction and res["lots"] == lots
            details.append((text, f"{res['direction']} {res['lots']} {res['ticker']}", ok))
        except Exception as exc:  # noqa: BLE001
            ok = False
            details.append((text, f"error: {exc}", False))
        correct += ok
    return correct / len(TRADE_CASES), details


def to_markdown(router, k, trade_acc, trade_details, elapsed):
    """Форматирует результаты в markdown-отчёт."""
    lines = [
        "# Результаты замера метрик",
        "",
        f"Модель: `{g.config.LLM_MODEL}`, время замера: {elapsed:.0f} с.",
        "",
        "## Роутер",
        "",
        f"- Размер датасета: {router['n']} запросов",
        f"- Accuracy (1-й запуск): **{router['accuracy']:.2f}**",
        f"- pass@{k}: **{router['pass_at_k']:.2f}**",
        f"- Стабильность (все {k} запуска дали одинаковую ветку): **{router['stability']:.2f}**",
        "",
        "| Ветка | Precision | Recall | F1 | Примеров |",
        "|---|---|---|---|---|",
    ]
    for cls, (p, r, f1, support) in router["per_class"].items():
        lines.append(f"| {cls} | {p:.2f} | {r:.2f} | {f1:.2f} | {support} |")
    macro_f1 = sum(v[2] for v in router["per_class"].values()) / len(router["per_class"])
    lines += ["", f"Macro-F1: **{macro_f1:.2f}**", "", "### Матрица ошибок (строки - истина, столбцы - предсказание)", ""]
    header = "| | " + " | ".join(prompts.ROUTES) + " |"
    lines += [header, "|" + "---|" * (len(prompts.ROUTES) + 1)]
    for t in prompts.ROUTES:
        lines.append(f"| **{t}** | " + " | ".join(str(router["confusion"][t][p]) for p in prompts.ROUTES) + " |")
    if router["errors"]:
        lines += ["", "### Ошибки роутера", ""]
        for e in router["errors"]:
            lines.append(f"- «{e['text']}»: ожидалось `{e['true']}`, получено `{e['preds'][0]}`")
    lines += ["", "## Разбор торговых поручений", "", f"Доля верно разобранных поручений: **{trade_acc:.2f}**", ""]
    for text, got, ok in trade_details:
        lines.append(f"- {'OK' if ok else 'ОШИБКА'}: «{text}» -> {got}")
    return "\n".join(lines) + "\n"


def main():
    """Запускает замер и сохраняет отчёт."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3, help="Сколько раз прогонять каждый запрос (для pass@k)")
    args = parser.parse_args()

    start = time.time()
    router = eval_router(args.k)
    trade_acc, trade_details = eval_trade_parsing()
    report = to_markdown(router, args.k, trade_acc, trade_details, time.time() - start)
    (EVAL_DIR / "results.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
