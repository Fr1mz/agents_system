from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import requests
from langchain_community.utilities import SQLDatabase

from config import Config


# =========================
# ENTRY POINT
# =========================
def handle_user_request(
    user_message: str,
    history: list[dict] | None = None,
    db_structure: dict | list | None = None,
) -> str:
    """
    Главная точка входа для внешнего проекта.

    Вход:
        user_message: текст запроса пользователя
        history: история диалога в формате
            [{"role": "user"|"assistant", "content": "..."}]
        db_structure: JSON-структура БД в raw-формате

    Выход:
        Готовый текстовый ответ для внешней веб-морды.
    """
    history = trim_history(history or [])
    user_message = (user_message or "").strip()

    if not user_message:
        return "Пустой запрос."

    try:
        return route_message(user_message, history, db_structure)
    except Exception as e:
        return f"Ошибка: {e}"


# =========================
# CORE SINGLETONS
# =========================
@lru_cache(maxsize=1)
def get_db() -> SQLDatabase:
    return SQLDatabase.from_uri(Config.db_url())


# =========================
# BASE MODEL CALL
# =========================
def call_chat_model(
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 300,
) -> str:
    payload = {
        "model": Config.MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    response = requests.post(
        Config.vllm_chat_url(),
        json=payload,
        timeout=Config.HTTP_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip()


# =========================
# ROUTER
# =========================
def route_with_model(user_message: str) -> dict[str, str]:
    router_prompt = f"""
Ты роутер агентной системы.

Верни ответ строго в JSON без markdown.

Допустимые варианты:
{{"agent":"calculator","input":"2+2"}}
{{"agent":"sql","input":"покажи число выживших пассажиров"}}
{{"agent":"chat","input":"привет"}}

Правила:
- если пользователь хочет вычислить математическое выражение, выбери calculator
- если пользователь хочет получить данные, статистику, выборку, агрегаты, фильтрацию по таблице или базе данных, выбери sql
- если пользователь просто общается, выбери chat
- если сомневаешься, выбери chat
- для calculator верни только математическое выражение
- для sql верни нормализованный смысл запроса для SQL-аналитика
- для chat верни обычный текст запроса

Сообщение пользователя:
{user_message}
""".strip()

    raw = call_chat_model(
        messages=[{"role": "user", "content": router_prompt}],
        temperature=0.0,
        max_tokens=120,
    )

    cleaned = raw.strip().replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"agent": "chat", "input": user_message}

    agent = parsed.get("agent")
    input_value = parsed.get("input", "")

    if agent not in {"calculator", "sql", "chat"}:
        return {"agent": "chat", "input": user_message}

    if not isinstance(input_value, str):
        return {"agent": "chat", "input": user_message}

    return {"agent": agent, "input": input_value.strip()}


# =========================
# CALCULATOR
# =========================
def is_valid_expression(expr: str) -> bool:
    expr = (expr or "").strip()
    if not expr:
        return False
    allowed = set("0123456789+-*/(). %")
    return set(expr) <= allowed


# nosec B307 - intentionally restricted eval for a tiny calculator tool
def calculator(expression: str) -> str:
    try:
        if not is_valid_expression(expression):
            return "Ошибка: недопустимые символы"
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Ошибка: {e}"


# =========================
# DB STRUCTURE NORMALIZATION
# =========================
def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    text = text.strip().lower()
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Zа-яА-Я0-9_]+", normalize_text(text))


def extract_rel_db_rows(db_structure: dict | list | None) -> list[dict]:
    if db_structure is None:
        return []

    if isinstance(db_structure, dict):
        rows = db_structure.get("rel_db_struct", [])
        if isinstance(rows, list):
            return rows
        return []

    if isinstance(db_structure, list):
        return db_structure

    return []


def build_table_catalog(db_structure: dict | list | None) -> list[dict[str, Any]]:
    rows = extract_rel_db_rows(db_structure)

    schema_comments: dict[str, str] = {}
    tables: dict[tuple[str, str], dict[str, Any]] = {}

    for row in rows:
        schema_name = (row.get("schema_name") or "").strip()
        table_name = (row.get("table_name") or "").strip()
        column_name = (row.get("column_name") or "").strip()

        schema_comment = (row.get("schema_comment") or "").strip()
        table_comment = (row.get("table_comment") or "").strip()
        column_comment = (row.get("column_comment") or "").strip()

        if schema_name and schema_comment:
            schema_comments[schema_name] = schema_comment

        if not schema_name or not table_name:
            continue

        key = (schema_name, table_name)

        if key not in tables:
            tables[key] = {
                "schema_name": schema_name,
                "schema_comment": schema_comment or schema_comments.get(schema_name, ""),
                "table_name": table_name,
                "table_comment": table_comment,
                "full_table_name": f"{schema_name}.{table_name}",
                "columns": [],
            }

        if column_name:
            tables[key]["columns"].append(
                {
                    "column_name": column_name,
                    "column_comment": column_comment,
                }
            )

    catalog = []
    for table in tables.values():
        parts = [
            table["schema_name"],
            table["schema_comment"],
            table["table_name"],
            table["table_comment"],
        ]

        for col in table["columns"]:
            parts.append(col["column_name"])
            parts.append(col["column_comment"])

        table["search_text"] = " | ".join([p for p in parts if p])
        catalog.append(table)

    return catalog


# =========================
# RETRIEVAL LAYER
# =========================
def lexical_table_score(user_query: str, table: dict[str, Any]) -> int:
    query_tokens = tokenize(user_query)
    if not query_tokens:
        return 0

    schema_name = normalize_text(table.get("schema_name"))
    schema_comment = normalize_text(table.get("schema_comment"))
    table_name = normalize_text(table.get("table_name"))
    table_comment = normalize_text(table.get("table_comment"))

    score = 0

    for token in query_tokens:
        if token in schema_comment:
            score += 4
        if token in table_comment:
            score += 6
        if token in schema_name:
            score += 2
        if token in table_name:
            score += 3

        for col in table.get("columns", []):
            col_name = normalize_text(col.get("column_name"))
            col_comment = normalize_text(col.get("column_comment"))

            if token in col_comment:
                score += 4
            if token in col_name:
                score += 2

    return score


def preselect_candidate_tables(
    user_query: str,
    catalog: list[dict[str, Any]],
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    top_n = top_n or Config.DB_RETRIEVER_PRESELECT

    scored = []
    for table in catalog:
        score = lexical_table_score(user_query, table)
        scored.append((score, table))

    scored.sort(key=lambda x: x[0], reverse=True)

    if scored and scored[0][0] == 0:
        return [item[1] for item in scored[:top_n]]

    return [item[1] for item in scored[:top_n]]


def compact_candidate_block(candidates: list[dict[str, Any]]) -> str:
    lines = []

    for idx, table in enumerate(candidates, start=1):
        lines.append(f"{idx}. schema_physical: {table['schema_name']}")
        lines.append(f"   schema_logical: {table.get('schema_comment', '')}")
        lines.append(f"   table_physical: {table['table_name']}")
        lines.append(f"   table_logical: {table.get('table_comment', '')}")

        cols = []
        for col in table.get("columns", []):
            col_name = col.get("column_name", "")
            col_comment = col.get("column_comment", "")
            cols.append(f"{col_name} ({col_comment})" if col_comment else col_name)

        lines.append(f"   columns: {', '.join(cols[:50])}")
        lines.append("")

    return "\n".join(lines).strip()


def llm_select_top_tables(
    user_query: str,
    candidates: list[dict[str, Any]],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    top_k = top_k or Config.DB_RETRIEVER_TOP_K

    if not candidates:
        return []

    prompt = f"""
Ты агент отбора таблиц для SQL-агента.

Твоя задача:
по запросу пользователя выбрать до {top_k} самых релевантных таблиц.

Верни строго JSON:
{{
  "tables": [
    {{"schema_name": "gr6", "table_name": "gr6test"}},
    {{"schema_name": "gr1", "table_name": "table1"}}
  ]
}}

Правила:
- выбирай только из списка кандидатов ниже
- если таблица явно не подходит, не включай её
- если достаточно 1-2 таблиц, не надо добивать до {top_k}
- ориентируйся на логические названия схем, таблиц и колонок
- физические имена нужны только для точного выбора

Запрос пользователя:
{user_query}

Кандидаты:
{compact_candidate_block(candidates)}
""".strip()

    raw = call_chat_model(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=300,
    )

    cleaned = raw.strip().replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(cleaned)
        selected = parsed.get("tables", [])
    except json.JSONDecodeError:
        return candidates[:top_k]

    selected_keys = {
        ((item.get("schema_name") or "").strip(), (item.get("table_name") or "").strip())
        for item in selected
        if isinstance(item, dict)
    }

    result = []
    for table in candidates:
        key = (table["schema_name"], table["table_name"])
        if key in selected_keys:
            result.append(table)

    if not result:
        return candidates[:top_k]

    return result[:top_k]


def find_top_tables(user_query: str, db_structure: dict | list | None) -> list[dict[str, Any]]:
    catalog = build_table_catalog(db_structure)
    candidates = preselect_candidate_tables(
        user_query,
        catalog,
        top_n=Config.DB_RETRIEVER_PRESELECT,
    )
    return llm_select_top_tables(
        user_query,
        candidates,
        top_k=Config.DB_RETRIEVER_TOP_K,
    )


# =========================
# SQL HELPERS
# =========================
def clean_sql(raw_sql: str) -> str:
    sql_text = raw_sql.strip()
    sql_text = sql_text.replace("```sql", "").replace("```", "").strip()
    return sql_text


def build_sql_table_context(selected_tables: list[dict[str, Any]]) -> str:
    lines = []

    for table in selected_tables:
        lines.append(f"SCHEMA PHYSICAL: {table['schema_name']}")
        lines.append(f"SCHEMA LOGICAL: {table.get('schema_comment', '')}")
        lines.append(f"TABLE PHYSICAL: {table['table_name']}")
        lines.append(f"TABLE LOGICAL: {table.get('table_comment', '')}")
        lines.append(f"FULL TABLE NAME: {table['full_table_name']}")
        lines.append("COLUMNS:")

        for col in table.get("columns", []):
            lines.append(
                f"- physical: {col.get('column_name', '')} | logical: {col.get('column_comment', '')}"
            )

        lines.append("")

    return "\n".join(lines).strip()


def generate_sql_from_text(user_message: str, selected_tables: list[dict[str, Any]]) -> str:
    context = build_sql_table_context(selected_tables)

    prompt = f"""
Ты SQL-агент для PostgreSQL.

Сгенерируй SQL только по разрешенным таблицам и колонкам ниже.
Используй только физические имена схем, таблиц и колонок.
Не придумывай несуществующие таблицы и поля.
Если для ответа нужно несколько таблиц, используй только те, что есть в списке.
Некоторые таблицы могут быть пустыми — это нормально.
Верни только SQL, без markdown и без пояснений.

Разрешенные таблицы:
{context}

Запрос пользователя:
{user_message}
""".strip()

    raw_sql = call_chat_model(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=300,
    )

    return clean_sql(raw_sql)


def detect_sql_operation(sql_text: str) -> str:
    match = re.match(r"^\s*([a-zA-Z]+)", sql_text)
    if not match:
        return "unknown"
    return match.group(1).lower()


def check_sql_permission(operation: str) -> tuple[bool, str]:
    permissions = Config.SQL_PERMISSIONS

    if operation == "select":
        allowed = permissions.get("select", False)
        return allowed, "Разрешено чтение данных" if allowed else "Чтение данных запрещено"

    if operation == "insert":
        allowed = permissions.get("insert", False)
        return allowed, "Разрешена вставка данных" if allowed else "Недостаточно прав: INSERT запрещен"

    if operation == "update":
        allowed = permissions.get("update", False)
        return allowed, "Разрешено изменение данных" if allowed else "Недостаточно прав: UPDATE запрещен"

    if operation == "delete":
        allowed = permissions.get("delete", False)
        return allowed, "Разрешено удаление данных" if allowed else "Недостаточно прав: DELETE запрещен"

    if operation == "alter":
        allowed = permissions.get("alter", False)
        return allowed, "Разрешено изменение структуры БД" if allowed else "Недостаточно прав: ALTER запрещен"

    if operation == "drop":
        allowed = permissions.get("drop", False)
        return allowed, "Разрешено удаление объектов БД" if allowed else "Недостаточно прав: DROP запрещен"

    if operation == "create":
        allowed = permissions.get("create", False)
        return allowed, "Разрешено создание объектов БД" if allowed else "Недостаточно прав: CREATE запрещен"

    return False, "Не удалось определить тип SQL-команды"


def extract_sql_table_refs(sql_text: str) -> list[str]:
    refs = []
    pattern = re.compile(r"\b(?:from|join)\s+([a-zA-Z0-9_\.]+)", re.IGNORECASE)

    for match in pattern.findall(sql_text):
        refs.append(match.strip())

    return refs


def validate_sql_tables(sql_text: str, selected_tables: list[dict[str, Any]]) -> tuple[bool, str]:
    allowed_full_names = {table["full_table_name"].lower() for table in selected_tables}
    allowed_bare_names = {table["table_name"].lower() for table in selected_tables}

    refs = extract_sql_table_refs(sql_text)

    if not refs:
        return False, "Не удалось определить таблицы в SQL"

    for ref in refs:
        ref_lower = ref.lower()
        if ref_lower in allowed_full_names:
            continue
        if ref_lower in allowed_bare_names:
            continue
        return False, f"SQL ссылается на таблицу вне shortlist: {ref}"

    return True, "SQL использует только разрешенные таблицы"


def execute_sql_if_allowed(sql_text: str, selected_tables: list[dict[str, Any]]) -> dict[str, Any]:
    operation = detect_sql_operation(sql_text)
    allowed, permission_comment = check_sql_permission(operation)

    result = {
        "operation": operation,
        "allowed": allowed,
        "permission_comment": permission_comment,
        "table_validation_ok": False,
        "table_validation_comment": "",
        "executed": False,
        "sql_result": "",
        "error": "",
    }

    if not allowed:
        return result

    table_validation_ok, table_validation_comment = validate_sql_tables(sql_text, selected_tables)
    result["table_validation_ok"] = table_validation_ok
    result["table_validation_comment"] = table_validation_comment

    if not table_validation_ok:
        result["error"] = table_validation_comment
        return result

    if operation != "select":
        result["error"] = "Выполнение пока разрешено только для SELECT"
        return result

    if not Config.SQL_EXECUTION_ENABLED:
        result["error"] = "Выполнение SQL отключено в конфиге"
        return result

    try:
        sql_result = get_db().run(sql_text)
        result["executed"] = True
        result["sql_result"] = str(sql_result)
        return result
    except Exception as e:
        result["error"] = str(e)
        return result


def format_selected_tables_block(selected_tables: list[dict[str, Any]]) -> str:
    if not selected_tables:
        return "НЕТ"

    lines = []
    for table in selected_tables:
        cols = ", ".join([col.get("column_name", "") for col in table.get("columns", [])[:20]])
        lines.append(
            f"- {table['full_table_name']} | logical: {table.get('table_comment', '')} | columns: {cols}"
        )
    return "\n".join(lines)


def format_sql_result_with_model(
    user_message: str,
    selected_tables: list[dict[str, Any]],
    sql_text: str,
    execution_info: dict[str, Any],
) -> str:
    operation = execution_info["operation"].upper()
    allowed = "Да" if execution_info["allowed"] else "Нет"
    executed = "Да" if execution_info["executed"] else "Нет"
    permission_comment = execution_info["permission_comment"]
    table_validation_ok = "Да" if execution_info["table_validation_ok"] else "Нет"
    table_validation_comment = execution_info["table_validation_comment"] or "НЕТ"
    sql_result = execution_info["sql_result"] or "НЕТ"
    error_text = execution_info["error"] or "НЕТ"

    prompt = f"""
Ты помощник SQL-агента.

Сформируй аккуратный, понятный и информативный ответ на русском языке.

Структура ответа:
1. Что запросил пользователь.
2. Какие таблицы были выбраны как наиболее подходящие.
3. Какая SQL-команда была сгенерирована.
4. Хватает ли прав.
5. Был ли выполнен запрос.
6. Если запрос выполнился — покажи результат.
7. Если не выполнился — кратко объясни причину.
8. В конце покажи SQL.

Пиши:
- кратко
- структурированно
- без markdown-таблиц
- без лишней воды

Данные:
Запрос пользователя: {user_message}
Выбранные таблицы:
{format_selected_tables_block(selected_tables)}

SQL: {sql_text}
Тип SQL-команды: {operation}
Хватает ли прав: {allowed}
Проверка таблиц пройдена: {table_validation_ok}
Комментарий по таблицам: {table_validation_comment}
Комментарий по правам: {permission_comment}
Был ли выполнен запрос: {executed}
Результат SQL: {sql_result}
Ошибка: {error_text}
""".strip()

    return call_chat_model(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500,
    )


# =========================
# CHAT HISTORY
# =========================
def trim_history(history: list[dict]) -> list[dict]:
    return history[-Config.CHAT_HISTORY_LIMIT:]


# =========================
# MAIN ROUTE
# =========================
def route_message(
    user_message: str,
    history: list[dict],
    db_structure: dict | list | None,
) -> str:
    router_result = route_with_model(user_message)
    target_agent = router_result["agent"]
    target_input = router_result["input"]

    if target_agent == "calculator":
        return calculator(target_input)

    if target_agent == "sql":
        if not db_structure:
            return "SQL-режим недоступен: не передана структура БД."

        selected_tables = find_top_tables(target_input, db_structure)

        if not selected_tables:
            return "Не удалось подобрать подходящие таблицы для SQL-запроса."

        sql_text = generate_sql_from_text(target_input, selected_tables)
        execution_info = execute_sql_if_allowed(sql_text, selected_tables)

        return format_sql_result_with_model(
            user_message=target_input,
            selected_tables=selected_tables,
            sql_text=sql_text,
            execution_info=execution_info,
        )

    model_messages = history + [{"role": "user", "content": target_input}]
    return call_chat_model(model_messages, temperature=0.7, max_tokens=300)


# =========================
# OPTIONAL LOCAL TEST
# =========================
if __name__ == "__main__":
    demo_db_structure = {
        "rel_db_struct": [
            {
                "schema_name": "gr6",
                "table_name": "gr6test",
                "column_name": "ref_pers",
                "schema_comment": "Люди",
                "table_comment": "Карточки людей",
                "column_comment": "Ссылка на человека",
            },
            {
                "schema_name": "gr6",
                "table_name": "gr6test",
                "column_name": "id",
                "schema_comment": "Люди",
                "table_comment": "Карточки людей",
                "column_comment": "Идентификатор записи",
            },
            {
                "schema_name": "gr6",
                "table_name": "gr6test",
                "column_name": "has_vector",
                "schema_comment": "Люди",
                "table_comment": "Карточки людей",
                "column_comment": "Есть ли вектор",
            },
            {
                "schema_name": "gr8",
                "table_name": "gr8docs",
                "column_name": "doc_name",
                "schema_comment": "Документы",
                "table_comment": "Карточки документов",
                "column_comment": "Название документа",
            },
        ]
    }

    samples = [
        "что ты умеешь?",
        "сколько будет 2 + 3?",
        "покажи записи по людям",
    ]

    history: list[dict[str, str]] = []

    for text in samples:
        answer = handle_user_request(
            user_message=text,
            history=history,
            db_structure=demo_db_structure,
        )
        print(f"\nUSER: {text}")
        print(f"ASSISTANT: {answer}")
        history = trim_history(
            history
            + [
                {"role": "user", "content": text},
                {"role": "assistant", "content": answer},
            ]
        )
