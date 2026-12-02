
import sqlite3

from agents.llm_utils import call_llm_json

from sql_validator import validate_sql


REFINER_PROMPT = """
You are the Refiner Agent in a multi-agent
Natural Language to SQL system.

Your responsibility is to correct SQL queries
that fail validation or execution.

You receive:
1. The original user question.
2. The database schema.
3. The current SQL query.
4. The validation or execution error.

Correct the SQL query while preserving the
original user's intended meaning.

RULES:

1. Use only tables and columns in the supplied schema.
2. Do not invent tables, columns or relationships.
3. Correct invalid table and column references.
4. Correct SQLite syntax errors.
5. Correct invalid aggregation and GROUP BY logic.
6. Correct join conditions only when supported by
   the supplied schema.
7. Do not change the user's intended calculation.
8. Generate exactly one SQLite SELECT query.
9. Do not generate data-modification statements.
10. Return a brief explanation of the correction.

If the query cannot be corrected using the schema,
return an empty SQL string and explain the reason.

Return only the requested JSON object.
"""


REFINER_SCHEMA = {
    "type": "object",
    "properties": {
        "sql": {
            "type": "string"
        },
        "explanation": {
            "type": "string"
        }
    },
    "required": [
        "sql",
        "explanation"
    ]
}


def execute_readonly(conn, sql, row_limit=100):

    conn.execute("PRAGMA query_only = ON")

    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", -1)
    }

    def authorizer(
        action,
        arg1,
        arg2,
        database,
        trigger
    ):

        if action in allowed_actions:
            return sqlite3.SQLITE_OK

        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)

    try:

        cursor = conn.cursor()
        cursor.execute(sql)

        if cursor.description is None:
            raise ValueError(
                "The SQL query did not return a result set."
            )

        columns = [
            item[0]
            for item in cursor.description
        ]

        rows = cursor.fetchmany(row_limit)

        return columns, rows

    finally:
        conn.set_authorizer(None)


def refine_sql(
    question,
    schema,
    initial_sql,
    initial_explanation,
    conn,
    max_attempts=2
):

    current_sql = initial_sql
    explanation = initial_explanation
    correction_history = []

    for attempt in range(max_attempts + 1):

        valid, message = validate_sql(current_sql)

        if valid:

            try:

                execute_readonly(
                    conn,
                    current_sql,
                    row_limit=1
                )

                return {
                    "validated": True,
                    "sql": current_sql,
                    "explanation": explanation,
                    "validation_message": (
                        "SQL passed syntax validation "
                        "and read-only execution testing."
                    ),
                    "attempts": attempt,
                    "correction_history": correction_history
                }

            except Exception as error:
                message = f"Execution test failed: {error}"

        if attempt == max_attempts:

            return {
                "validated": False,
                "sql": current_sql,
                "explanation": explanation,
                "validation_message": str(message),
                "attempts": attempt,
                "correction_history": correction_history
            }

        correction_prompt = f"""
ORIGINAL USER QUESTION:
{question}

DATABASE SCHEMA:
{schema}

CURRENT SQL:
{current_sql}

VALIDATION OR EXECUTION ERROR:
{message}

CORRECTION ATTEMPT:
{attempt + 1}

Correct the SQL query.
"""

        correction = call_llm_json(
            REFINER_PROMPT,
            correction_prompt,
            REFINER_SCHEMA
        )

        corrected_sql = correction["sql"].strip()

        if not corrected_sql:

            return {
                "validated": False,
                "sql": current_sql,
                "explanation": correction["explanation"],
                "validation_message": (
                    "Refiner could not produce a corrected query."
                ),
                "attempts": attempt + 1,
                "correction_history": correction_history
            }

        correction_history.append({
            "attempt": attempt + 1,
            "error": str(message),
            "corrected_sql": corrected_sql,
            "explanation": correction["explanation"]
        })

        current_sql = corrected_sql
        explanation = correction["explanation"]

    return {
        "validated": False,
        "sql": current_sql,
        "explanation": explanation,
        "validation_message": "Maximum attempts reached.",
        "attempts": max_attempts,
        "correction_history": correction_history
    }
