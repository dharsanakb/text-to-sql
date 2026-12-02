import re
from collections import deque

from agents.llm_utils import call_llm_json


SELECTOR_PROMPT = """
You are the Schema Selector Agent in a domain-independent
Natural Language to SQL system.

You receive:
1. The original user question.
2. The Decomposer Agent's structured intent.
3. The actual database schema.

Your task is to identify the exact database elements
needed to answer the question.

SELECT:
- Relevant tables.
- Relevant columns.
- Output attributes.
- Measure columns.
- Filter columns.
- Grouping columns.
- Sorting columns.
- Required join relationships.

IMPORTANT RULES:

1. Use ONLY tables and columns in the supplied schema.
2. Preserve the exact spelling of table and column names.
3. Search across ALL supplied tables.
4. A requested measure may belong to a different table
   from the requested output attribute.
5. Include columns required for filters, grouping,
   aggregation, sorting and joins.
6. Use only explicitly listed candidate relationships.
7. Never invent a foreign-key relationship.
8. Do not generate SQL.
9. Do not assume any particular business domain.
10. Do not select unrelated tables or columns.
11. If a requested attribute or measure is unavailable,
    explain this in notes.
12. For questions involving entities with or without
    related records, identify the relevant tables and
    listed relationship.
13. Select every column only when complete records
    are explicitly requested.

Return only the required JSON object.
"""


SELECTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "selected_tables": {
            "type": "array",
            "items": {"type": "string"}
        },
        "selected_columns": {
            "type": "array",
            "items": {"type": "string"}
        },
        "selected_joins": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "left_table": {"type": "string"},
                    "left_column": {"type": "string"},
                    "right_table": {"type": "string"},
                    "right_column": {"type": "string"}
                },
                "required": [
                    "left_table",
                    "left_column",
                    "right_table",
                    "right_column"
                ]
            }
        },
        "notes": {
            "type": "string"
        }
    },
    "required": [
        "selected_tables",
        "selected_columns",
        "selected_joins",
        "notes"
    ]
}


def normalize_column_name(value):
    """
    Normalize column names for semantic comparison.

    Examples:
    EmployeeName -> employee name
    employee_id -> employee id
    TotalRevenue -> total revenue
    """

    value = str(value).strip()

    value = re.sub(
        r"\s*\([^)]*\)\s*$",
        "",
        value
    )

    value = re.sub(
        r"([a-z0-9])([A-Z])",
        r"\1 \2",
        value
    )

    value = re.sub(
        r"([A-Z])([A-Z][a-z])",
        r"\1 \2",
        value
    )

    value = value.replace("_", " ")

    value = re.sub(
        r"[^a-zA-Z0-9 ]",
        " ",
        value
    )

    return re.sub(
        r"\s+",
        " ",
        value
    ).lower().strip()


def get_column_name(column):
    """
    Remove datatype information from a schema column.
    """

    return re.sub(
        r"\s*\([^)]*\)\s*$",
        "",
        str(column).strip()
    )


def parse_schema(schema):
    """
    Extract tables and columns from the database schema.
    """

    tables = {}
    current_table = None

    for line in schema.splitlines():

        line = line.strip()

        if line.startswith("Table:"):

            current_table = line.split(
                ":",
                1
            )[1].strip()

            if current_table:
                tables[current_table] = []

        elif (
            line.startswith("Candidate Relationships:")
            or line.startswith("Selected Candidate Relationships:")
        ):

            current_table = None

        elif line.startswith("-") and current_table:

            column = line[1:].strip()

            if (
                "=" not in column
                and "(inferred" not in column.lower()
            ):
                tables[current_table].append(column)

    return tables


def extract_candidate_joins(schema):
    """
    Extract relationships explicitly provided by database.py.
    """

    pattern = (
        r"-\s*([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)"
        r"\s*=\s*"
        r"([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)"
        r"\s+\(inferred"
    )

    return [
        tuple(part.strip() for part in match)
        for match in re.findall(
            pattern,
            schema,
            flags=re.IGNORECASE
        )
    ]


def match_semantic_columns(columns, attributes):
    """
    Match semantic attribute descriptions to actual columns.
    """

    requested = [
        normalize_column_name(item)
        for item in attributes
        if isinstance(item, str)
        and normalize_column_name(item)
    ]

    matched = []

    for column in columns:

        actual_name = get_column_name(column)

        normalized = normalize_column_name(actual_name)

        actual_tokens = set(normalized.split())

        for item in requested:

            requested_tokens = set(item.split())

            if normalized == item:

                matched.append(column)
                break

            # A single word such as "name", "id" or "amount" should find
            # CustomerName / OrderID / SalesAmount in any domain.
            if requested_tokens.issubset(actual_tokens):

                matched.append(column)
                break

            if (
                len(requested_tokens) > 1
                and requested_tokens.issubset(actual_tokens)
            ):

                matched.append(column)
                break

    return matched


def is_full_record_request(question):
    """
    Detect explicit requests for complete records.
    """

    question = question.lower()

    phrases = [
        "all records",
        "all details",
        "all information",
        "complete details",
        "full details",
        "complete records",
        "full records",
        "all columns",
        "all fields",
        "entire dataset",
        "everything about"
    ]

    if any(phrase in question for phrase in phrases):
        return True

    # Domain-independent form: "all order details", "every field", etc.
    return bool(re.search(
        r"\b(all|full|complete|every)\b.{0,40}"
        r"\b(details|records|columns|fields|information|data)\b",
        question,
    ))


def find_join_path(
    start_table,
    target_table,
    candidate_joins
):
    """
    Find a path between tables using only supplied relationships.
    """

    if start_table == target_table:
        return []

    graph = {}

    for join in candidate_joins:

        left_table, _, right_table, _ = join

        graph.setdefault(
            left_table,
            []
        ).append((right_table, join))

        graph.setdefault(
            right_table,
            []
        ).append((left_table, join))

    queue = deque([
        (start_table, [])
    ])

    visited = {start_table}

    while queue:

        current, path = queue.popleft()

        for neighbor, relationship in graph.get(
            current,
            []
        ):

            if neighbor in visited:
                continue

            new_path = path + [relationship]

            if neighbor == target_table:
                return new_path

            visited.add(neighbor)

            queue.append((
                neighbor,
                new_path
            ))

    return None


def select_schema(question, intent, schema):
    """
    Select relevant database tables, columns and joins.

    Function signature is kept compatible with the pipeline.
    """

    available_tables = parse_schema(schema)

    if not available_tables:
        raise ValueError(
            "No tables were found in the database schema."
        )

    candidate_joins = extract_candidate_joins(schema)

    prompt = f"""
ORIGINAL USER QUESTION:

{question}


DECOMPOSED QUERY INTENT:

{intent}


AVAILABLE DATABASE SCHEMA:

{schema}


TASK:

Identify the tables, columns and relationships needed
to answer the original question.

Search every table for the requested attributes and measures.

Include columns required for:
- Output
- Filtering
- Aggregation
- Grouping
- Sorting
- Joining

Use only relationships listed in the schema.

Return only the required JSON object.
"""

    result = call_llm_json(
        SELECTOR_PROMPT,
        prompt,
        SELECTOR_SCHEMA
    )

    if not isinstance(result, dict):
        raise ValueError(
            "Selector Agent returned an invalid response."
        )

    notes = result.get("notes", "")

    if not isinstance(notes, str):
        notes = ""

    # --------------------------------------------------
    # 1. Validate selected tables
    # --------------------------------------------------

    selected_tables = []

    for table in result.get("selected_tables", []):

        if (
            isinstance(table, str)
            and table in available_tables
            and table not in selected_tables
        ):

            selected_tables.append(table)

    # --------------------------------------------------
    # 2. Read decomposed intent
    # --------------------------------------------------

    required_output = intent.get(
        "required_output",
        []
    )

    measures = intent.get(
        "measures",
        []
    )

    grouping = intent.get(
        "grouping",
        []
    )

    filters = intent.get(
        "filters",
        []
    )

    if not isinstance(required_output, list):
        required_output = []

    if not isinstance(measures, list):
        measures = []

    if not isinstance(grouping, list):
        grouping = []

    if not isinstance(filters, list):
        filters = []

    # --------------------------------------------------
    # 3. Identify filter attributes
    # --------------------------------------------------

    filter_attributes = []

    for condition in filters:

        if not isinstance(condition, str):
            continue

        match = re.match(
            r"\s*([A-Za-z_][A-Za-z0-9_ ]*?)"
            r"\s*(?:=|!=|>=|<=|>|<|\bLIKE\b|\bIN\b)",
            condition,
            flags=re.IGNORECASE
        )

        if match:
            filter_attributes.append(
                match.group(1).strip()
            )

    # --------------------------------------------------
    # 4. Match requested attributes across all tables
    # --------------------------------------------------

    output_tables = []
    measure_tables = []

    output_matches = {}
    measure_matches = {}

    for table, columns in available_tables.items():

        output_columns = match_semantic_columns(
            columns,
            required_output
        )

        measure_columns = match_semantic_columns(
            columns,
            measures
        )

        if output_columns:

            output_tables.append(table)

            output_matches[table] = output_columns

        if measure_columns:

            measure_tables.append(table)

            measure_matches[table] = measure_columns

    # --------------------------------------------------
    # 5. Add relevant tables
    # --------------------------------------------------

    for table in output_tables + measure_tables:

        if table not in selected_tables:
            selected_tables.append(table)

    # Keep LLM-selected tables for filter-only and
    # relationship-based questions.

    if not selected_tables:

        notes += (
            " No matching tables were confidently identified "
            "from the requested output attributes or measures."
        )

    # --------------------------------------------------
    # 6. Handle complete-record requests
    # --------------------------------------------------

    if is_full_record_request(question):

        if not selected_tables and len(available_tables) == 1:

            selected_tables = list(available_tables.keys())

    # --------------------------------------------------
    # 7. Validate LLM-selected columns
    # --------------------------------------------------

    selected_columns = []

    for item in result.get("selected_columns", []):

        if not isinstance(item, str) or "." not in item:
            continue

        table, column = item.rsplit(".", 1)

        if table not in selected_tables:
            continue

        if table not in available_tables:
            continue

        normalized = normalize_column_name(column)

        for available_column in available_tables[table]:

            actual_name = get_column_name(
                available_column
            )

            if normalize_column_name(actual_name) == normalized:

                full_name = f"{table}.{actual_name}"

                if full_name not in selected_columns:
                    selected_columns.append(full_name)

                break

    # --------------------------------------------------
    # 8. Add columns required by the decomposed intent
    # --------------------------------------------------

    requested_attributes = (
        required_output
        + measures
        + grouping
        + filter_attributes
    )

    for table in selected_tables:

        columns = available_tables[table]

        chosen_columns = []

        chosen_columns.extend(
            match_semantic_columns(
                columns,
                requested_attributes
            )
        )

        if is_full_record_request(question):
            chosen_columns.extend(columns)

        for column in chosen_columns:

            actual_name = get_column_name(column)

            full_name = f"{table}.{actual_name}"

            if full_name not in selected_columns:
                selected_columns.append(full_name)

    # --------------------------------------------------
    # 9. Identify required joins
    # --------------------------------------------------

    required_joins = []

    relevant_tables = list(dict.fromkeys(
        output_tables + measure_tables
    ))

    for index, source_table in enumerate(relevant_tables):

        for target_table in relevant_tables[index + 1:]:

            if source_table == target_table:
                continue

            path = find_join_path(
                source_table,
                target_table,
                candidate_joins
            )

            if path is None:

                notes += (
                    f" No listed relationship connects "
                    f"{source_table} and {target_table}."
                )

                continue

            for relationship in path:

                if relationship not in required_joins:
                    required_joins.append(relationship)

    # --------------------------------------------------
    # 10. Accept only valid LLM-proposed joins
    # --------------------------------------------------

    normalized_candidates = []

    for join in candidate_joins:

        left_table, left_column, right_table, right_column = join

        normalized_candidates.append((
            left_table,
            get_column_name(left_column),
            right_table,
            get_column_name(right_column)
        ))

    all_joins = list(required_joins)

    for join in result.get("selected_joins", []):

        if not isinstance(join, dict):
            continue

        candidate = (
            join.get("left_table", ""),
            get_column_name(join.get("left_column", "")),
            join.get("right_table", ""),
            get_column_name(join.get("right_column", ""))
        )

        reverse = (
            candidate[2],
            candidate[3],
            candidate[0],
            candidate[1]
        )

        if (
            candidate in normalized_candidates
            or reverse in normalized_candidates
        ):

            if (
                candidate not in all_joins
                and reverse not in all_joins
            ):

                all_joins.append(candidate)

    # --------------------------------------------------
    # 11. Validate final joins and include join columns
    # --------------------------------------------------

    selected_joins = []

    for (
        left_table,
        left_column,
        right_table,
        right_column
    ) in all_joins:

        if (
            left_table not in selected_tables
            or right_table not in selected_tables
        ):
            continue

        left_exists = any(
            get_column_name(column) == left_column
            for column in available_tables[left_table]
        )

        right_exists = any(
            get_column_name(column) == right_column
            for column in available_tables[right_table]
        )

        if not left_exists or not right_exists:
            continue

        selected_joins.append({
            "left_table": left_table,
            "left_column": left_column,
            "right_table": right_table,
            "right_column": right_column
        })

        for table, column in [
            (left_table, left_column),
            (right_table, right_column)
        ]:

            full_name = f"{table}.{column}"

            if full_name not in selected_columns:
                selected_columns.append(full_name)

    # --------------------------------------------------
    # 12. Report missing measures
    # --------------------------------------------------

    if measures and not measure_tables:

        notes += (
            " Requested measure could not be matched to "
            "a column in the supplied schema: "
            + ", ".join(map(str, measures))
        )

    # --------------------------------------------------
    # 13. Build selected schema for SQL Generator
    # --------------------------------------------------

    selected_schema_parts = []

    for table in selected_tables:

        selected_schema_parts.append(
            f"Table: {table}"
        )

        selected_schema_parts.append("Columns:")

        for column in available_tables[table]:

            actual_name = get_column_name(column)

            full_name = f"{table}.{actual_name}"

            if full_name in selected_columns:

                selected_schema_parts.append(
                    f"- {column}"
                )

    selected_schema_parts.append(
        "Selected Candidate Relationships:"
    )

    if selected_joins:

        for join in selected_joins:

            selected_schema_parts.append(
                f"- {join['left_table']}."
                f"{join['left_column']} = "
                f"{join['right_table']}."
                f"{join['right_column']}"
            )

    else:

        selected_schema_parts.append(
            "- No candidate join selected."
        )

    selected_schema = "\n".join(
        selected_schema_parts
    )

    # --------------------------------------------------
    # 14. Return result
    # --------------------------------------------------

    return {
        "selected_tables": selected_tables,
        "selected_columns": selected_columns,
        "selected_joins": selected_joins,
        "selected_schema": selected_schema,
        "notes": notes
    }