
import re
from collections import deque

from agents.llm_utils import call_llm_json


SELECTOR_PROMPT = """
You are the Selector Agent in a multi-agent
Natural Language to SQL system.

Your responsibility is to identify the database
schema elements needed to answer the user's question.

You receive:
1. The original natural language question.
2. The Decomposer Agent's structured intent.
3. The available database schema.

Identify:
- Relevant tables.
- Relevant columns.
- Required join relationships.
- Columns needed for aggregation.
- Columns needed for grouping and filtering.
- Columns needed for sorting.

IMPORTANT RULES:

1. Use only tables and columns in the supplied schema.
2. Return table names exactly as provided.
3. Return columns using table.column format.
4. Select only columns relevant to the question.
5. Use required_output as the primary guide for output columns.
6. Include additional columns required for filters,
   grouping, aggregation and sorting.
7. Use candidate joins only when listed in the schema.
8. Never invent relationships.
9. Do not generate SQL.

AGGREGATION AND MEASURE SELECTION:

1. Always examine the measures field in the
   decomposed intent.

2. A requested measure is equally important as
   a requested output column.

3. If the question asks for sales amount, identify
   the actual column containing sales information.

4. Search across ALL supplied tables for the
   requested measure.

5. Do not assume that the measure belongs to
   the same table as the output attribute.

6. For example, if the question requests customer
   names based on sales amount:

   - Identify the customer name column.
   - Identify the actual sales amount column.
   - Identify the customer key in both tables.
   - Identify the candidate relationship connecting
     the customer table and sales table.

7. Include all necessary tables and columns.

8. If the measure cannot be found, explain this
   in notes. Never invent a measure column.

9. For aggregation, include the actual numerical
   column needed for SUM, AVG, MIN or MAX.

10. Include columns required for grouping and
    joining even when they are not displayed.

IMPORTANT DISTINCTION:

- "Show all customer names":
  Select CustomerName only.

- "Show customer IDs and names":
  Select CustomerID and CustomerName.

- "Show all customer records":
  Select all columns.

- "Show customer details":
  Select all relevant customer columns.

- "Count all customers":
  Select the table and the column required for counting.

Match semantic names to actual schema columns.

Examples:
- name -> CustomerName (when the entity is customer)
- customer name -> CustomerName
- customer ID -> CustomerID
- segment -> Segment
- sales amount -> TotalSalesAmount (if present)

JOIN RULES:

- Use only relationships provided in the schema.
- Include both tables involved in a required join.
- Include both join columns.
- Never invent foreign-key relationships.
- If no candidate relationship connects required
  tables, explain this in notes.

Return only the requested JSON structure.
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


def normalize_column_name(column):
    """
    Normalize a column name for semantic comparison.

    Examples:
    CustomerName -> customer name
    Customer_ID -> customer id
    TotalSalesAmount -> total sales amount
    """

    column = str(column).strip()

    column = re.sub(
        r"\s*\([^)]*\)\s*$",
        "",
        column
    )

    column = re.sub(
        r"([a-z0-9])([A-Z])",
        r"\1 \2",
        column
    )

    column = column.replace("_", " ")

    column = re.sub(r"[^a-zA-Z0-9 ]", " ", column)

    column = re.sub(r"\s+", " ", column)

    return column.lower().strip()


def get_column_name(column):
    """
    Extract actual column name without data type.
    """

    return re.sub(
        r"\s*\([^)]*\)\s*$",
        "",
        str(column).strip()
    )


def parse_schema(schema):
    """
    Extract tables and their column descriptions.
    """

    tables = {}

    current_table = None

    for line in schema.splitlines():

        line = line.strip()

        if line.startswith("Table:"):

            current_table = line.replace(
                "Table:", ""
            ).strip()

            tables[current_table] = []

        elif line.startswith("-") and current_table:

            column = line[1:].strip()

            if (
                "=" not in column
                and "(inferred" not in column.lower()
            ):
                tables[current_table].append(column)

        elif (
            line.startswith("Candidate Relationships:")
            or line.startswith("Selected Candidate Relationships:")
        ):

            current_table = None

    return tables


def extract_candidate_joins(schema):
    """
    Extract only explicitly supplied candidate relationships.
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


def match_required_columns(
    columns,
    required_output,
    entities=None
):
    """
    Match output attributes to actual schema columns.
    """

    entities = entities or []

    entity_text = " ".join(
        str(item).lower() for item in entities
    )

    requested = {
        normalize_column_name(item)
        for item in required_output
    }

    matched = []

    for column in columns:

        actual_name = get_column_name(column)

        normalized = normalize_column_name(actual_name)

        if normalized in requested:
            matched.append(column)
            continue

        if "name" in requested:

            if (
                "customer" in entity_text
                and normalized == "customer name"
            ):
                matched.append(column)
                continue

        if "id" in requested:

            if (
                "customer" in entity_text
                and normalized == "customer id"
            ):
                matched.append(column)
                continue

        for item in requested:

            if (
                len(item.split()) > 1
                and item in normalized
            ):
                matched.append(column)
                break

    return matched


def match_measure_columns(columns, measures):
    """
    Match requested measures to actual numerical
    measure columns.

    Example:
    sales_amount -> TotalSalesAmount
    """

    requested = [
        normalize_column_name(item)
        for item in measures
    ]

    matched = []

    for column in columns:

        actual_name = get_column_name(column)

        normalized = normalize_column_name(actual_name)

        actual_tokens = set(normalized.split())

        for measure in requested:

            requested_tokens = set(measure.split())

            if not requested_tokens:
                continue

            # Exact match
            if normalized == measure:
                matched.append(column)
                break

            # Match when all requested measure words
            # are present in the actual column name.
            if requested_tokens.issubset(actual_tokens):
                matched.append(column)
                break

    return matched


def match_semantic_columns(columns, attributes):
    """
    Match grouping, filtering and sorting attributes
    to actual schema columns.
    """

    requested = {
        normalize_column_name(item)
        for item in attributes
        if isinstance(item, str)
    }

    matched = []

    for column in columns:

        actual_name = get_column_name(column)

        normalized = normalize_column_name(actual_name)

        for item in requested:

            if not item:
                continue

            if normalized == item:
                matched.append(column)
                break

            if (
                len(item.split()) > 1
                and set(item.split()).issubset(
                    set(normalized.split())
                )
            ):
                matched.append(column)
                break

    return matched


def is_full_record_request(question):
    """
    Identify explicit requests for complete records.
    """

    question = question.lower()

    full_record_terms = [
        "all records",
        "all details",
        "all information",
        "complete details",
        "full details",
        "complete records",
        "full records",
        "all columns",
        "all fields",
        "customer details",
        "customer records"
    ]

    return any(
        term in question
        for term in full_record_terms
    )


def find_join_path(start_table, target_table, candidate_joins):
    """
    Find a path between two tables using only
    supplied candidate relationships.

    Returns the relationships needed to connect
    the two tables.
    """

    if start_table == target_table:
        return []

    graph = {}

    for join in candidate_joins:

        left_table, left_column, right_table, right_column = join

        graph.setdefault(left_table, []).append(
            (right_table, join)
        )

        graph.setdefault(right_table, []).append(
            (left_table, join)
        )

    queue = deque([(start_table, [])])

    visited = {start_table}

    while queue:

        current, path = queue.popleft()

        for neighbor, relationship in graph.get(current, []):

            if neighbor in visited:
                continue

            new_path = path + [relationship]

            if neighbor == target_table:
                return new_path

            visited.add(neighbor)

            queue.append((neighbor, new_path))

    return None



def detect_purchase_existence(question, intent):
    """
    Detect questions that ask whether a customer has related sales
    records. Returns 'absent', 'present', or None.
    """
    q = " ".join(str(question).lower().replace("'", "").split())
    intent_text = " ".join(
        str(item).lower()
        for field in ("filters", "notes", "sub_queries")
        for item in (intent.get(field, []) if isinstance(intent.get(field, []), list)
                     else [intent.get(field, "")])
    )

    purchase_terms = (
        "purchase", "purchases", "purchased", "buy", "bought",
        "sales", "sale", "orders", "order", "matching sales records"
    )
    if not any(term in q or term in intent_text for term in purchase_terms):
        return None

    negative_phrases = (
        "not made", "not make", "never made", "never make",
        "without", "no purchase", "no purchases", "no sales",
        "no sale", "havent made", "hasnt made", "didnt make",
        "have not made", "has not made", "have never",
        "has never", "zero purchases", "zero sales",
        "no matching sales records", "has no matching"
    )
    if any(phrase in q or phrase in intent_text for phrase in negative_phrases):
        return "absent"

    positive_phrases = (
        "have made", "has made", "made purchases",
        "made a purchase", "with purchases", "with purchase",
        "with sales", "at least one purchase", "at least one sale",
        "who purchased", "who bought", "at least one matching sales record"
    )
    if any(phrase in q or phrase in intent_text for phrase in positive_phrases):
        return "present"

    return None


def find_customer_table(available_tables):
    """Find the table that contains customer identifying columns."""
    for table, columns in available_tables.items():
        names = {
            normalize_column_name(get_column_name(column))
            for column in columns
        }
        if "customer id" in names and (
            "customer name" in names or "name" in names
        ):
            return table
    return None


def find_related_sales_table(customer_table, candidate_joins, available_tables):
    """
    Find a table connected to the customer table by an explicitly
    supplied candidate relationship. No relationship is invented.
    """
    related = []
    for left_table, left_column, right_table, right_column in candidate_joins:
        if left_table == customer_table:
            other = right_table
        elif right_table == customer_table:
            other = left_table
        else:
            continue

        if other not in available_tables:
            continue

        table_hint = any(
            word in other.lower()
            for word in ("sale", "sales", "order", "purchase", "transaction")
        )
        related.append((0 if table_hint else 1, other,
                        (left_table, get_column_name(left_column),
                         right_table, get_column_name(right_column))))

    if not related:
        return None, None

    related.sort(key=lambda item: (item[0], item[1]))
    _, table, relationship = related[0]
    return table, relationship

def select_schema(question, intent, schema):

    available_tables = parse_schema(schema)

    if not available_tables:
        raise ValueError(
            "No tables could be identified in the database schema."
        )

    candidate_joins = extract_candidate_joins(schema)

    # --------------------------------------------------
    # 1. Get LLM selection
    # --------------------------------------------------

    prompt = f"""
ORIGINAL QUESTION:
{question}

DECOMPOSED INTENT:
{intent}

DATABASE SCHEMA:
{schema}

SELECTOR INSTRUCTIONS:

1. Identify the relevant tables.
2. Select exact columns required.
3. Return columns in table.column format.
4. Match required_output to actual schema columns.
5. Identify all requested measures across ALL tables.
6. Include columns needed for filters, grouping,
   aggregation and sorting.
7. Do not select only the entity table when a
   measure belongs to another table.
8. Identify candidate relationships connecting
   the selected tables.
9. Select all columns only when complete records
   or all details are explicitly requested.
10. Use only supplied candidate relationships.
11. Never invent table names or columns.
12. Explain missing measures or relationships in notes.

Return the required JSON object.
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
    # 2. Validate LLM-selected tables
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
    # 3. Extract intent attributes
    # --------------------------------------------------

    required_output = intent.get("required_output", [])

    measures = intent.get("measures", [])

    grouping = intent.get("grouping", [])

    filters = intent.get("filters", [])

    entities = intent.get("entities", [])

    if not isinstance(required_output, list):
        required_output = []

    if not isinstance(measures, list):
        measures = []

    if not isinstance(grouping, list):
        grouping = []

    if not isinstance(filters, list):
        filters = []

    # --------------------------------------------------
    # 4. Detect relationship-existence questions
    # --------------------------------------------------

    existence_type = detect_purchase_existence(question, intent)
    existence_customer_table = None
    existence_related_table = None
    existence_relationship = None

    if existence_type:
        existence_customer_table = find_customer_table(available_tables)

        if existence_customer_table:
            (
                existence_related_table,
                existence_relationship
            ) = find_related_sales_table(
                existence_customer_table,
                candidate_joins,
                available_tables
            )

            if existence_customer_table not in selected_tables:
                selected_tables.append(existence_customer_table)

            if (
                existence_related_table
                and existence_related_table not in selected_tables
            ):
                selected_tables.append(existence_related_table)

            # These questions return customer records, not sales records.
            if not required_output or any(
                str(item).strip().lower() in {"all columns", "all fields"}
                for item in required_output
            ):
                required_output = ["customer ID", "customer name"]

            if existence_relationship is None:
                notes += (
                    " | Could not find an explicitly supplied candidate "
                    "relationship from the customer table to a related "
                    "sales/transaction table. No join was invented."
                )
            else:
                notes += (
                    " | Relationship-existence condition detected: "
                    f"{existence_type}. Use the selected relationship to "
                    "test for matching sales records."
                )

    # --------------------------------------------------
    # 5. Identify output and measure tables
    # --------------------------------------------------

    output_tables = []

    measure_tables = []

    output_matches = {}

    measure_matches = {}

    for table, columns in available_tables.items():

        matched_output = match_required_columns(
            columns,
            required_output,
            entities
        )

        matched_measures = match_measure_columns(
            columns,
            measures
        )

        if matched_output:

            output_tables.append(table)

            output_matches[table] = matched_output

        if matched_measures:

            measure_tables.append(table)

            measure_matches[table] = matched_measures

    # Add missing output tables
    for table in output_tables:

        if table not in selected_tables:
            selected_tables.append(table)

    # Add missing measure tables
    for table in measure_tables:

        if table not in selected_tables:
            selected_tables.append(table)

    # --------------------------------------------------
    # 5. Identify additional grouping and filter columns
    # --------------------------------------------------

    extra_attributes = list(grouping)

    for filter_condition in filters:

        if isinstance(filter_condition, str):

            # Extract the attribute before the operator
            match = re.match(
                r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|!=|>=|<=|>|<|LIKE|IN)",
                filter_condition,
                flags=re.IGNORECASE
            )

            if match:
                extra_attributes.append(match.group(1))

    # --------------------------------------------------
    # 6. Recover required columns
    # --------------------------------------------------

    selected_columns = []

    # Preserve valid LLM-selected columns
    for column in result.get("selected_columns", []):

        if not isinstance(column, str) or "." not in column:
            continue

        table, column_name = column.rsplit(".", 1)

        if table not in selected_tables:
            continue

        if table not in available_tables:
            continue

        requested_name = normalize_column_name(column_name)

        for available_column in available_tables[table]:

            actual_name = get_column_name(available_column)

            if normalize_column_name(actual_name) == requested_name:

                full_name = f"{table}.{actual_name}"

                if full_name not in selected_columns:
                    selected_columns.append(full_name)

                break

    # Recover output, measures, grouping and filter columns
    for table in selected_tables:

        columns = available_tables[table]

        chosen_columns = []

        chosen_columns.extend(
            match_required_columns(
                columns,
                required_output,
                entities
            )
        )

        chosen_columns.extend(
            match_measure_columns(
                columns,
                measures
            )
        )

        chosen_columns.extend(
            match_semantic_columns(
                columns,
                extra_attributes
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
    # 7. Find required join paths
    # --------------------------------------------------

    required_joins = []

    # Existence/absence queries require the customer-to-sales relationship
    # even though no sales measure is being aggregated.
    if existence_relationship:
        required_joins.append(existence_relationship)

    # Connect output tables with measure tables
    for output_table in output_tables:

        for measure_table in measure_tables:

            if output_table == measure_table:
                continue

            path = find_join_path(
                output_table,
                measure_table,
                candidate_joins
            )

            if path is None:

                notes += (
                    f" | No candidate join path found between "
                    f"{output_table} and {measure_table}."
                )

                continue

            for relationship in path:

                if relationship not in required_joins:
                    required_joins.append(relationship)

    # --------------------------------------------------
    # 8. Validate LLM-selected joins
    # --------------------------------------------------

    selected_joins = []

    normalized_candidates = [
        (
            t1,
            get_column_name(c1),
            t2,
            get_column_name(c2)
        )
        for t1, c1, t2, c2 in candidate_joins
    ]

    all_joins = list(required_joins)

    for join in result.get("selected_joins", []):

        if not isinstance(join, dict):
            continue

        left_table = join.get("left_table", "")

        left_column = get_column_name(
            join.get("left_column", "")
        )

        right_table = join.get("right_table", "")

        right_column = get_column_name(
            join.get("right_column", "")
        )

        candidate = (
            left_table,
            left_column,
            right_table,
            right_column
        )

        reverse = (
            right_table,
            right_column,
            left_table,
            left_column
        )

        if (
            left_table in selected_tables
            and right_table in selected_tables
            and (
                candidate in normalized_candidates
                or reverse in normalized_candidates
            )
            and candidate not in all_joins
            and reverse not in all_joins
        ):

            all_joins.append(candidate)

    # Validate joins and include join columns
    for join in all_joins:

        left_table, left_column, right_table, right_column = join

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

        validated_join = {
            "left_table": left_table,
            "left_column": left_column,
            "right_table": right_table,
            "right_column": right_column
        }

        if validated_join not in selected_joins:
            selected_joins.append(validated_join)

        for table, column in [
            (left_table, left_column),
            (right_table, right_column)
        ]:

            full_name = f"{table}.{column}"

            if full_name not in selected_columns:
                selected_columns.append(full_name)

    # --------------------------------------------------
    # 9. Report missing measures
    # --------------------------------------------------

    if measures and not measure_tables:

        notes += (
            " | Requested measure could not be matched "
            "to any column in the supplied database schema: "
            + ", ".join(str(item) for item in measures)
        )

    # --------------------------------------------------
    # 10. Build selected schema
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

    for join in selected_joins:

        selected_schema_parts.append(
            f"- {join['left_table']}.{join['left_column']} = "
            f"{join['right_table']}.{join['right_column']}"
        )

    if not selected_joins:

        selected_schema_parts.append(
            "- No candidate join selected."
        )

    selected_schema = "\n".join(
        selected_schema_parts
    )

    return {
        "selected_tables": selected_tables,
        "selected_columns": selected_columns,
        "selected_joins": selected_joins,
        "selected_schema": selected_schema,
        "notes": notes
    }
