
import json
import re

from agents.llm_utils import call_llm_json


GENERATOR_PROMPT = """
You are a SQLite SQL generation agent in a multi-agent
Natural Language to SQL system.

Your task is to generate exactly ONE valid SQLite SELECT query.

STRICT RULES:

1. Use ONLY the tables and columns provided in the selected schema.
2. Never invent, rename, or assume column names.
3. Preserve the exact spelling of table and column names.
4. Use only explicitly provided relationships for JOIN operations.
5. Use INNER JOIN when matching records are required.
6. Use LEFT JOIN when the question asks for records that may
   not have matching records in another table.
7. Use WHERE for row-level filters.
8. Use GROUP BY for grouped aggregations.
9. Use HAVING for aggregate filters.
10. Use COUNT(*) for counting records.
11. Use SUM() for totals.
12. Use AVG() for averages.
13. Use MAX() and MIN() when requested.
14. Use ORDER BY only when sorting is requested or necessary
    to satisfy an explicit ranking request.
15. Use LIMIT only when the user explicitly requests a number
    of records, such as top 5, top 10, first 10, or limit 20.
16. Never assume that the user wants the top 10 records.
17. Never generate LIMIT 0.
18. Generate read-only SELECT statements only.
19. Do not include explanations or comments inside the SQL.
20. If the schema cannot answer the question, set answerable to false.

AGGREGATION RULES:

- If the user asks for total quantity per customer,
  use SUM(Quantity) and GROUP BY customer.
- If the user asks for total sales per customer,
  use SUM(SalesAmount) and GROUP BY customer.
- If the user asks for average sales,
  use AVG(SalesAmount).
- If the user asks for customers whose total quantity
  exceeds a threshold, use HAVING SUM(Quantity) > threshold.
- Do not use WHERE for conditions involving aggregated values.

IMPORTANT LIMIT RULE:

If the user asks:
"Find the total quantity purchased by each customer"

Generate results for all matching customers.
Do NOT add ORDER BY or LIMIT unless requested.

OUTPUT RULES:

Return ONLY one valid JSON object.

The JSON must contain exactly these fields:

{
    "answerable": true,
    "sql": "SELECT query here",
    "explanation": "Short explanation"
}

Do not return:
- Markdown code fences
- Text before the JSON
- Text after the JSON
- Suggestions
- Additional SQL queries
- Natural language inside the SQL field

The SQL field must contain only executable SQLite SQL.
"""


GENERATOR_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {
            "type": "boolean"
        },
        "sql": {
            "type": "string"
        },
        "explanation": {
            "type": "string"
        }
    },
    "required": [
        "answerable",
        "sql",
        "explanation"
    ]
}


def parse_selected_schema(selected_schema):
    """
    Extract selected tables and their columns.

    Expected format:

    Table: customers_200
    Columns:
    - CustomerID (INTEGER)
    - CustomerName (TEXT)

    Selected Candidate Relationships:
    - customers_200.CustomerID = sales_200.CustomerID
    """

    tables = {}

    current_table = None
    reading_columns = False

    for line in selected_schema.splitlines():

        line = line.strip()

        if line.startswith("Table:"):

            current_table = line.split(
                ":",
                1
            )[1].strip()

            if current_table:
                tables[current_table] = []

            reading_columns = False

        elif line == "Columns:":

            reading_columns = True

        elif (
            line.startswith("Selected Candidate Relationships:")
            or line.startswith("Candidate Relationships:")
        ):

            reading_columns = False
            current_table = None

        elif (
            line.startswith("-")
            and current_table
            and reading_columns
        ):

            column_definition = line[1:].strip()

            # Remove SQL datatype
            match = re.match(
                r"^(.+?)\s+\([^)]+\)\s*$",
                column_definition
            )

            if match:
                column_name = match.group(1).strip()

            else:
                column_name = column_definition.strip()

            if (
                column_name
                and column_name not in tables[current_table]
            ):

                tables[current_table].append(
                    column_name
                )

    return tables


def quote_identifier(identifier):
    """
    Safely quote SQLite table and column identifiers.
    """

    return (
        '"'
        + identifier.replace('"', '""')
        + '"'
    )


def generate_list_query(tables, question):
    """
    Generate a deterministic SELECT query for simple
    listing requests.
    """

    if len(tables) != 1:
        return None

    table_name, columns = next(
        iter(tables.items())
    )

    if not columns:
        return None

    column_sql = ", ".join(
        quote_identifier(column)
        for column in columns
    )

    return (
        f"SELECT {column_sql} "
        f"FROM {quote_identifier(table_name)};"
    )


def is_simple_list_request(question, intent):
    """
    Determine whether a query is a simple listing request
    that can be generated without an LLM.
    """

    intent_type = str(
        intent.get("intent", "")
    ).lower()

    if intent_type not in [
        "list",
        "select",
        "show",
        "retrieve",
        "view"
    ]:
        return False

    if intent.get("filters"):
        return False

    if intent.get("aggregations"):
        return False

    if intent.get("grouping"):
        return False

    if intent.get("sorting"):
        return False

    if intent.get("sub_queries"):
        return False

    question_lower = question.lower()

    # Explicit row limits require additional query handling.
    if re.search(
        r"\b(top|first|last|limit)\s+\d+\b",
        question_lower
    ):
        return False

    return True


def validate_generated_sql(sql, tables):
    """
    Perform basic safety checks on generated SQL.

    The Refiner Agent performs additional syntax and
    read-only execution validation.
    """

    if not isinstance(sql, str):
        raise ValueError(
            "Generated SQL must be a string."
        )

    sql = sql.strip()

    # Remove accidental Markdown fences.
    sql = re.sub(
        r"^```(?:sql)?\s*",
        "",
        sql,
        flags=re.IGNORECASE
    )

    sql = re.sub(
        r"\s*```$",
        "",
        sql
    ).strip()

    if not sql:
        raise ValueError(
            "SQL Generator returned an empty query."
        )

    if not re.match(
        r"^\s*SELECT\b",
        sql,
        re.IGNORECASE
    ):
        raise ValueError(
            "Generated SQL must start with SELECT."
        )

    # Allow only one SQL statement.
    statements = [
        statement.strip()
        for statement in sql.split(";")
        if statement.strip()
    ]

    if len(statements) != 1:
        raise ValueError(
            "SQL Generator must return exactly one SQL statement."
        )

    forbidden = [
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "CREATE",
        "ALTER",
        "REPLACE",
        "ATTACH",
        "DETACH",
        "PRAGMA"
    ]

    for keyword in forbidden:

        if re.search(
            rf"\b{keyword}\b",
            sql,
            re.IGNORECASE
        ):
            raise ValueError(
                f"Unsafe SQL keyword detected: {keyword}"
            )

    return statements[0] + ";"


def remove_unrequested_limit(sql, question):
    """
    Remove an automatically generated LIMIT when the
    user did not explicitly request a row limit.
    """

    question_lower = question.lower()

    explicit_limit = re.search(
        r"\b(top|first|last|limit)\s+\d+\b",
        question_lower
    )

    if explicit_limit:
        return sql

    # Remove only a trailing numeric LIMIT clause.
    sql = re.sub(
        r"\s+LIMIT\s+\d+\s*;?$",
        "",
        sql,
        flags=re.IGNORECASE
    )

    return sql.strip()


def generate_sql(question, intent, selected_schema):

    # ==============================================
    # 1. PARSE SELECTED SCHEMA
    # ==============================================

    tables = parse_selected_schema(
        selected_schema
    )

    if not tables:

        return {
            "answerable": False,
            "sql": "",
            "explanation": (
                "The selected schema does not contain "
                "any recognizable tables."
            )
        }

    if not any(tables.values()):

        return {
            "answerable": False,
            "sql": "",
            "explanation": (
                "No valid columns were supplied by "
                "the Selector Agent."
            )
        }

    # ==============================================
    # 2. CASE 1: SIMPLE LIST REQUEST
    # Deterministic SQL generation
    # ==============================================

    if is_simple_list_request(question, intent):

        sql = generate_list_query(
            tables,
            question
        )

        if sql:

            sql = validate_generated_sql(
                sql,
                tables
            )

            selected_column_count = sum(
                len(columns)
                for columns in tables.values()
            )

            explanation = (
                f"Selected {selected_column_count} "
                f"requested column(s) from the "
                f"verified schema. "
                f"No joins or additional SQL operations "
                f"were required."
            )

            print(
                "\n[SQL GENERATOR] "
                "Deterministic list query generated:",
                flush=True
            )

            print(
                sql,
                flush=True
            )

            return {
                "answerable": True,
                "sql": sql,
                "explanation": explanation
            }

    # ==============================================
    # 3. CASE 2: COMPLEX REQUEST
    # Use LLM for filters, joins and aggregations
    # ==============================================

    prompt = f"""
ORIGINAL USER QUESTION:

{question}


DECOMPOSED QUERY INTENT:

{json.dumps(intent, ensure_ascii=False, indent=2)}


AVAILABLE DATABASE SCHEMA:

{selected_schema}


PARSED TABLES AND COLUMNS:

{json.dumps(tables, ensure_ascii=False, indent=2)}


TASK:

Generate exactly one SQLite SELECT query.

IMPORTANT INSTRUCTIONS:

- Answer the original user question exactly.
- Use only the exact table and column names above.
- Do not invent any columns.
- Do not invent relationships.
- Use only explicitly supplied candidate joins.
- Do not add a LIMIT unless the original question explicitly requests one.
- Do not assume the user wants the top 10 records.
- Do not add unnecessary sorting.
- Use the correct aggregation and grouping.
- Use HAVING for aggregate filters.
- Include all requested output columns.
- Do not include explanations inside the SQL.

Return only the JSON object required by the system instructions.
"""

    print(
        "\n[SQL GENERATOR] Calling LLM for complex query.",
        flush=True
    )

    result = call_llm_json(
        GENERATOR_PROMPT,
        prompt,
        GENERATOR_SCHEMA
    )

    # ==============================================
    # 4. CHECK ANSWERABILITY
    # ==============================================

    if not result.get("answerable", False):

        return {
            "answerable": False,
            "sql": "",
            "explanation": result.get(
                "explanation",
                "The selected schema cannot answer this question."
            )
        }

    # ==============================================
    # 5. EXTRACT GENERATED SQL
    # ==============================================

    sql = result.get(
        "sql",
        ""
    )

    if not isinstance(sql, str):
        raise ValueError(
            "SQL Generator returned an invalid SQL field."
        )

    sql = sql.strip()

    if not sql:
        raise ValueError(
            "SQL Generator returned an empty SQL query."
        )

    # Remove unrequested LIMIT clauses
    sql = remove_unrequested_limit(
        sql,
        question
    )

    # ==============================================
    # 6. VALIDATE SQL
    # ==============================================

    sql = validate_generated_sql(
        sql,
        tables
    )

    explanation = result.get(
        "explanation",
        "SQL query generated using the selected schema."
    )

    if not isinstance(explanation, str):
        explanation = "SQL query generated successfully."

    print(
        "\n[SQL GENERATOR] Generated SQL:",
        flush=True
    )

    print(
        sql,
        flush=True
    )

    # ==============================================
    # 7. RETURN RESULT
    # ==============================================

    return {
        "answerable": True,
        "sql": sql,
        "explanation": explanation
    }
