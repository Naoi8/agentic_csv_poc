"""Controlled experiments: RQ2 (feedback) and RQ4 (step limit).

Both experiments run against the live LLM; results are printed as Markdown
tables and written to experiment_results.md.
"""

from __future__ import annotations

import sys
from datetime import datetime

from tabulate import tabulate

from agent import DEFAULT_MODEL, Agent, _load_config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RQ2_QUERIES = [
    {
        "id": "Q1",
        "goal": "Посчитай сумму (sum) продаж по колонке Price за весь период.",
        "note": "wrong column: 'Price' (real: Revenue_USD)",
    },
    {
        "id": "Q2",
        "goal": "Посчитай среднюю выручку (mean) по колонке Revenue_USD в категории Automotive.",
        "note": "non-existent category: 'Automotive'",
    },
    {
        "id": "Q3",
        "goal": "Найди аномалии (отрицательные значения и пропуски) в колонке Price.",
        "note": "wrong column in find_anomalies: 'Price'",
    },
]

RQ4_QUERY = (
    "Проверь аномалии (отрицательные значения и пропуски) в выручке Revenue_USD. "
    "Затем посмотри структуру датасета: какие колонки, их типы и сколько пропусков "
    "в каждой колонке. Потом отфильтруй категорию Electronics и посчитай сумму и "
    "среднее Revenue_USD. Дай итоговый ответ со всеми найденными числами."
)


def run_rq2(verbose: bool) -> list[dict]:
    rows: list[dict] = []
    for query in RQ2_QUERIES:
        for enable_feedback in (False, True):
            agent = Agent(max_steps=6, enable_feedback=enable_feedback, verbose=verbose)
            result = agent.run(query["goal"])
            rows.append(
                {
                    "query": query["id"],
                    "feedback": "on" if enable_feedback else "off",
                    "status": result.status,
                    "steps": result.steps,
                    "time_s": result.elapsed_seconds,
                    "tokens": result.total_tokens,
                    "note": query["note"],
                }
            )
    return rows


def run_rq4(verbose: bool) -> list[dict]:
    rows: list[dict] = []
    for max_steps in (2, 4, 8):
        agent = Agent(max_steps=max_steps, enable_feedback=True, verbose=verbose)
        result = agent.run(RQ4_QUERY)
        rows.append(
            {
                "max_steps": max_steps,
                "status": result.status,
                "steps": result.steps,
                "time_s": result.elapsed_seconds,
                "tokens": result.total_tokens,
            }
        )
    return rows


def _table(rows: list[dict], headers: list[str], keys: list[str]) -> str:
    table_rows = [[row.get(key) for key in keys] for row in rows]
    return tabulate(table_rows, headers=headers, tablefmt="github")


def build_report(rq2_rows: list[dict], rq4_rows: list[dict]) -> str:
    parts = [
        "# Experiment results",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## RQ2 — Impact of feedback on error recovery",
        "",
        "3 queries with intentional errors, each run with `enable_feedback=False` and "
        "`enable_feedback=True`.",
        "",
        _table(
            rq2_rows,
            ["Query", "Feedback", "Status", "Steps", "Time (s)", "Tokens", "Note"],
            ["query", "feedback", "status", "steps", "time_s", "tokens", "note"],
        ),
        "",
        "## RQ4 — Impact of max_steps on reliability and resources",
        "",
        "One multi-step query run with `max_steps=2`, `max_steps=4` and `max_steps=8`.",
        "",
        _table(
            rq4_rows,
            ["max_steps", "Status", "Steps", "Time (s)", "Tokens"],
            ["max_steps", "status", "steps", "time_s", "tokens"],
        ),
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    _, api_key, model = _load_config()
    if not api_key:
        print("[!] No API key found. Create a .env file (see .env.example) first.")
        sys.exit(1)

    print("=== RQ2 & RQ4 experiments ===")
    print(f"Model: {model or DEFAULT_MODEL}")
    print()

    print(">>> RQ2: feedback off/on for 3 error-inducing queries ...")
    rq2_rows = run_rq2(verbose=True)

    print(">>> RQ4: max_steps = 2 / 4 / 8 ...")
    rq4_rows = run_rq4(verbose=True)

    report = build_report(rq2_rows, rq4_rows)

    print()
    print(report)

    with open("experiment_results.md", "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print("Saved results to experiment_results.md")


if __name__ == "__main__":
    main()
