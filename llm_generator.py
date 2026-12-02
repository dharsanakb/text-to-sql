import json
import re

from agents.llm_utils import call_llm_json


GENERATOR_PROMPT = """
You are a SQLite SQL Generation Agent in a
domain-independent Natural Language to SQL system.

Your task is to generate exactly ONE valid SQLite SELECT query
that answers the user's original question.

STRICT RULES:

1. Use ONLY tables and columns in the selected schema.
2. Preserve exact table and column names.
3. Never invent columns, tables or relationships.
4. Use only explicitly supplied candidate relationships.
5. Use INNER JOIN when matching records are required.
6. Use LEFT JOIN when unmatched records must be retained.
7. Use EXISTS or INNER JOIN for existence conditions.
8. Use NOT EXISTS or LEFT JOIN ... IS NULL for
   absence-of-related-records conditions.
9. Use WHERE for row-level filters.
10. Use GROUP BY for grouped aggregations.
11. Use HAVING for conditions on aggregate values.
12. Use COUNT(*) for counting records.
13. Use SUM() for totals.
14. Use AVG() for averages.
15. Use MIN() and MAX() when requested.
16. Use ORDER BY only when sorting is requested or
    necessary to satisfy a ranking request.
17. Use LIMIT only when explicitly requested.
18. Never assume a default top-10 limit.
19. Do not generate LIMIT 0.
20. Generate read-only SELECT statements only.
21. Do not include SQL comments or explanations inside SQL.
22. If the schema cannot answer the question, set
    answerable to false.
23. Do not assume any particular dataset or business domain.

AGGREGATION RULES:

- Identify the correct numerical column before aggregating.
- Include appropriate grouping columns.
- Use HAVING for aggregate conditions.
- Do not use WHERE for aggregate conditions.
- Do not aggregate an identifier unless the question requires it.
- Avoid unnecessary joins that could duplicate records.

OUTPUT:

Return only one valid JSON object containing exactly:

{
    "answerable": true,
    "sql": "SELECT query here",
    "explanation": "Short explanation"
}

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
    Extract selected tables and columns.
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

            definition = line[1:].strip()

            match = re.match(
                r"^(.+?)\s+\([^)]+\)\s*$",
                definition
            )

            if match:
                column_name = match.group(1).strip()

            else:
                column_name = definition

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
        + str(identifier).replace('"', '""')
        + '"'
    )


def generate_list_query(tables, question):
    """
    Generate a deterministic query for a simple
    listing request involving one selected table.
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
    Identify simple listing requests that do not
    require filters, joins or aggregations.
    """

    intent_type = str(
        intent.get("intent", "")
    ).lower()

    valid_intents = {
        "list",
        "select",
        "show",
        "retrieve",
        "view"
    }

    if intent_type not in valid_intents:
        return False

    if any(
        intent.get(key)
        for key in [
            "filters",
            "aggregations",
            "grouping",
            "sorting",
            "sub_queries"
        ]
    ):
        return False

    if re.search(
        r"\b(top|first|last|limit)\s+\d+\b",
        question.lower()
    ):
        return False

    return True


SQL_KEYWORDS = {
    "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "OUTER",
    "ON", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "LIMIT",
    "AS", "AND", "OR", "NOT", "NULL", "IS", "IN", "LIKE", "BETWEEN",
    "DISTINCT", "CASE", "WHEN", "THEN", "ELSE", "END", "SUM", "AVG",
    "COUNT", "MIN", "MAX", "ROUND", "WITH", "UNION", "ALL", "EXISTS",
}


def identifier_key(name):
    """Normalise an identifier for comparison, ignoring case and punctuation."""

    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def name_tokens(name):
    """Split an identifier into normalised semantic tokens."""

    text = str(name)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    tokens = []
    for token in text.split():
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


def repair_identifiers(sql, tables):
    """
    Map invented identifiers back to real schema columns.

    A small model may write first_name, id or timestamp when the schema
    contains StudentName, SensorID and no timestamp at all. This repair is
    schema-driven and domain-independent: it never invents a new name.
    """

    table_lookup = {identifier_key(table): table for table in tables}

    literals = []

    def mask_literal(match):
        literals.append(match.group(0))
        return f"__SQLSTR{len(literals) - 1}__"

    masked = re.sub(r"'(?:[^']|'')*'", mask_literal, sql)

    # Prefer columns from tables actually used by the query.
    sql_key = identifier_key(masked)
    columns = []
    for table, table_columns in tables.items():
        if identifier_key(table) in sql_key:
            columns.extend(table_columns)
    for table, table_columns in tables.items():
        if identifier_key(table) not in sql_key:
            columns.extend(table_columns)

    column_lookup = {}
    for column in columns:
        column_lookup.setdefault(identifier_key(column), column)

    # Aliases are not columns and must never be rewritten.
    aliases = set(
        re.findall(r"\bAS\s+([A-Za-z_][A-Za-z0-9_]*)\b", masked, re.IGNORECASE)
    )
    for alias in re.findall(
        r"\b(?:FROM|JOIN)\s+(?:\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_]*)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\b",
        masked,
        re.IGNORECASE,
    ):
        aliases.add(alias)

    # Unquoted multi-word columns first: Order ID -> "Order ID".
    for column in sorted(columns, key=lambda c: -len(str(c))):
        column = str(column)
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", column):
            continue
        pattern = (
            r'(?<![A-Za-z0-9_"\'`])'
            + re.escape(column)
            + r'(?![A-Za-z0-9_"\'`])'
        )
        masked = re.sub(
            pattern, quote_identifier(column), masked, flags=re.IGNORECASE
        )

    def best_column(token):
        key = identifier_key(token)
        wanted = set(name_tokens(token))
        best = None
        best_score = 0.0

        for column in columns:
            actual = set(name_tokens(column))
            if not actual:
                continue
            score = len(wanted & actual) / len(wanted | actual)

            if key.endswith("id") and "id" in actual:
                score = max(score, 0.7)
            if key.endswith("name") and "name" in actual:
                score = max(score, 0.7)

            if score > best_score:
                best, best_score = column, score

        return best if best_score >= 0.4 else None

    def replace_token(match):
        token = match.group(0)
        if token.upper() in SQL_KEYWORDS:
            return token
        if len(token) == 1 or token in aliases:
            return token

        key = identifier_key(token)

        if key in column_lookup:
            return quote_identifier(column_lookup[key])

        if key in table_lookup:
            return quote_identifier(table_lookup[key])

        found = best_column(token)
        if found:
            return quote_identifier(found)

        # No schema match: keep the query executable by using NULL.
        return "NULL"

    repaired = re.sub(
        r"\b[A-Za-z_][A-Za-z0-9_]*\b", replace_token, masked
    )

    for index, literal in enumerate(literals):
        repaired = repaired.replace(f"__SQLSTR{index}__", literal)

    return repaired


def insert_clause(sql, clause):
    """Insert a clause before ORDER BY / LIMIT, keeping one trailing semicolon."""

    body = sql.strip().rstrip(";")
    match = re.search(r"\s(ORDER\s+BY|LIMIT)\b", body, re.IGNORECASE)
    if match:
        body = body[:match.start()] + " " + clause + body[match.start():]
    else:
        body = body + " " + clause
    return body + ";"


def apply_requested_grouping(sql, intent, tables):
    """Add GROUP BY when the decomposer requested grouping but the model omitted it."""

    grouping = intent.get("grouping", [])
    if not isinstance(grouping, list) or not grouping:
        return sql
    if re.search(r"\bGROUP\s+BY\b", sql, re.IGNORECASE):
        return sql

    columns = []
    for table_columns in tables.values():
        columns.extend(table_columns)

    group_columns = []
    for attribute in grouping:
        wanted = set(name_tokens(attribute))
        for column in columns:
            actual = set(name_tokens(column))
            if wanted and wanted.issubset(actual):
                quoted = quote_identifier(column)
                if quoted not in group_columns:
                    group_columns.append(quoted)
                break

    if not group_columns:
        return sql

    return insert_clause(sql, "GROUP BY " + ", ".join(group_columns))


def apply_requested_limit(sql, intent):
    """Honor an explicit limit when the model omitted it."""

    limit = intent.get("limit", 0)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        return sql
    if re.search(r"\bLIMIT\s+\d+\b", sql, re.IGNORECASE):
        return sql
    return insert_clause(sql, f"LIMIT {limit}")


def validate_generated_sql(sql, tables):
    """
    Perform basic SQL safety validation.

    The Refiner Agent performs additional SQLite
    syntax and read-only execution validation.
    """

    if not isinstance(sql, str):

        raise ValueError(
            "Generated SQL must be a string."
        )

    sql = sql.strip()

    # Remove accidental Markdown code fences.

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

    # Only SELECT statements are allowed.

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
    Remove an automatically generated LIMIT clause
    if the user did not request a row limit.
    """

    explicit_limit = re.search(
        r"\b(top|first|last|limit)\s+\d+\b",
        question.lower()
    )

    if explicit_limit:
        return sql

    return re.sub(
        r"\s+LIMIT\s+\d+\s*;?$",
        "",
        sql,
        flags=re.IGNORECASE
    ).strip()


def generate_sql(question, intent, selected_schema):

    # ----------------------------------------------
    # 1. Parse selected schema
    # ----------------------------------------------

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
                "No valid columns were supplied "
                "by the Selector Agent."
            )
        }

    # ----------------------------------------------
    # 2. Handle simple listing requests
    # ----------------------------------------------

    if is_simple_list_request(
        question,
        intent
    ):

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

            return {
                "answerable": True,
                "sql": sql,
                "explanation": (
                    f"Generated a listing query using "
                    f"{selected_column_count} "
                    f"schema-verified column(s)."
                )
            }

    # ----------------------------------------------
    # 3. Generate complex SQL using the LLM
    # ----------------------------------------------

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

Generate exactly one valid SQLite SELECT query
that answers the original user question.

IMPORTANT INSTRUCTIONS:

- Use only the exact table and column names above.
- Do not invent tables or columns.
- Use only the supplied candidate relationships.
- Include all requested output attributes.
- Apply the requested filters.
- Use the correct aggregation and grouping.
- Use HAVING for aggregate conditions.
- Apply sorting only when requested.
- Apply LIMIT only when explicitly requested.
- Avoid unnecessary joins and duplicate rows.
- Handle relationship existence and absence correctly.
- Do not assume a particular dataset domain.
- If the schema cannot answer the question,
  set answerable to false.

Return only the required JSON object.
"""

    result = call_llm_json(
        GENERATOR_PROMPT,
        prompt,
        GENERATOR_SCHEMA
    )

    # ----------------------------------------------
    # 4. Check answerability
    # ----------------------------------------------

    if not isinstance(result, dict):

        return {
            "answerable": False,
            "sql": "",
            "explanation": (
                "SQL Generator returned an invalid response."
            )
        }

    if not result.get("answerable", False):

        return {
            "answerable": False,
            "sql": "",
            "explanation": result.get(
                "explanation",
                "The selected schema cannot answer this question."
            )
        }

    # ----------------------------------------------
    # 5. Extract SQL
    # ----------------------------------------------

    sql = result.get(
        "sql",
        ""
    )

    if not isinstance(sql, str) or not sql.strip():

        raise ValueError(
            "SQL Generator returned an empty or invalid SQL query."
        )

    sql = sql.strip()

    # ----------------------------------------------
    # 6. Remove unrequested LIMIT
    # ----------------------------------------------

    sql = remove_unrequested_limit(
        sql,
        question
    )

    sql = repair_identifiers(sql, tables)
    sql = apply_requested_grouping(sql, intent, tables)
    sql = apply_requested_limit(sql, intent)

    # ----------------------------------------------
    # 7. Validate SQL
    # ----------------------------------------------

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

    # ----------------------------------------------
    # 8. Return result
    # ----------------------------------------------

    return {
        "answerable": True,
        "sql": sql,
        "explanation": explanation
    }