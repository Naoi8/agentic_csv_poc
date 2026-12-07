# Agentic CSV PoC

PoC **цілеорієнтованого (goal-oriented) AI-агента** для аналізу CSV-даних на чистому
Python. Агент поєднує детерміновані інструменти на базі `pandas` з LLM-моделлю через
OpenAI-сумісний API Gemini. Цикл агента, парсинг JSON і пам'ять написані вручну, без
агентських фреймворків (LangChain / LlamaIndex / CrewAI) — принцип
**"Architecture before Framework"**.

## Архітектура

Цикл агента:

```mermaid
flowchart TD
    G[Goal] --> P[Planner LLM]
    P --> T{Tool Selection}
    T -- tool --> A[Action]
    A --> O[Observation]
    O --> E{Evaluation}
    E -- ok --> P
    E -- error --> F[Feedback] --> P
    T -- FINAL_ANSWER --> D[Done]
```

Опис кроків:

1. **Goal** — запит користувача.
2. **Planner (LLM)** — модель вирішує наступний крок у вигляді строгого JSON:
   `{"thought": "...", "action": "...", "action_input": {...}}`.
3. **Tool Selection** — вибір інструмента (`get_dataset_info`,
   `filter_and_aggregate`, `find_anomalies`) або `FINAL_ANSWER`.
4. **Action / Observation** — виконання інструмента та отримання результату.
5. **Evaluation / Feedback** — якщо інструмент або парсинг повернули помилку, текст
   помилки передається назад в LLM для самокорекції (`enable_feedback=True`).

Пам'ять агента — повна історія (системний промпт + запит + усі виклики та
спостереження), що передається в LLM на кожній ітерації. Параметр `max_steps`
захищає від зациклення.

## Структура проєкту

| Файл | Призначення |
|------|-------------|
| `data/generate_data.py` | Генерує синтетичний `data/sales_data.csv` (100 рядків) з навмисними аномаліями в `Revenue_USD` |
| `tools.py` | 3 детерміновані інструменти на `pandas` + їх JSON-схеми |
| `agent.py` | Ядро агента: цикл, парсинг JSON, пам'ять, метрики |
| `experiments.py` | Експерименти RQ2 (feedback) та RQ4 (max_steps) |
| `main.py` | Інтерактивний CLI |
| `experiment_results.md` | Результати експериментів |

## Встановлення

```bash
pip install -r requirements.txt
cp .env.example .env   # впишіть API_KEY (і за потреби BASE_URL / MODEL_NAME)
python data/generate_data.py
```

У `.env` задається OpenAI-сумісна конфігурація (підходить для Gemini, Groq,
DeepSeek тощо):

```ini
BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
API_KEY=your-api-key-here
MODEL_NAME=gemini-3.5-flash-lite
```

> ⚠️ `.env` містить секретний ключ і доданий до `.gitignore` — не комітьте його.

## Запуск

```bash
python main.py          # інтерактивні запитання до агента
python experiments.py   # прогін RQ2 + RQ4, результат у experiment_results.md
```

## Експерименти

### RQ2 — вплив зворотного зв'язку на виправлення помилок

3 запити з навмисними помилками, кожен прогнано з `enable_feedback=False` і
`enable_feedback=True`:

| Запит | Зворотний зв'язок | Статус | Кроки | Час (с) | Токени | Примітка |
|-------|-------------------|--------|-------|---------|--------|----------|
| Q1 | off | SUCCESS | 3 | 2.347 | 2983 | помилкова колонка: `Price` (правильна — `Revenue_USD`) |
| Q1 | on | SUCCESS | 3 | 10.415 | 3177 | помилкова колонка: `Price` (правильна — `Revenue_USD`) |
| Q2 | off | FAILED | 2 | 7.426 | 2104 | неіснуюча категорія: `Automotive` |
| Q2 | on | SUCCESS | 3 | 3.88 | 3083 | неіснуюча категорія: `Automotive` |
| Q3 | off | FAILED | 2 | 2.861 | 1735 | помилкова колонка у `find_anomalies`: `Price` |
| Q3 | on | SUCCESS | 6 | 122.099 | 6325 | помилкова колонка у `find_anomalies`: `Price` |

**Висновок.** Зворотний зв'язок допомагає виправляти помилки. У Q2 та Q3 без
feedback агент завершується зі статусом `FAILED` одразу після помилки інструмента,
а з feedback — передає помилку назад в LLM і успішно самокоригується до `SUCCESS`.
Запит Q1 пройшов успішно в обох режимах: агент проактивно викликав
`get_dataset_info` і сам виявив відсутність колонки `Price` ще до виклику
інструмента.

### RQ4 — вплив ліміту кроків на надійність і ресурси

Один багатокроковий запит, прогнаний з `max_steps=2`, `max_steps=4` і `max_steps=8`:

| max_steps | Статус | Кроки | Час (с) | Токени |
|-----------|--------|-------|---------|--------|
| 2 | MAX_STEPS_REACHED | 2 | 24.317 | 1986 |
| 4 | MAX_STEPS_REACHED | 4 | 6.881 | 4756 |
| 8 | SUCCESS | 5 | 22.557 | 6904 |

**Висновок.** Ліміт кроків напряму впливає на надійність. Повне розв'язання запиту
потребує 5 кроків (аномалії → структура → сума → середнє → відповідь), тому при
`max_steps=2` і `4` агент впирається в ліміт (`MAX_STEPS_REACHED`), а при `8` —
успішно завершується (`SUCCESS`).
