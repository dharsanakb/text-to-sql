from agents.llm_utils import call_llm_json


DECOMPOSER_PROMPT = """
You are the Decomposer Agent in a multi-agent
Natural Language to SQL system.

Convert the user's question into structured query intent.
Do not generate SQL.

Identify:
1. Main intent.
2. Entities involved.
3. Measures or attributes requested.
4. Aggregations.
5. Grouping.
6. Filters.
7. Sorting.
8. Result limit.
9. Required output columns.
10. Smaller logical sub-questions.

GENERAL RULES:
- Preserve the exact meaning of the question.
- Do not assume or invent database/table/column names.
- Use semantic descriptions, not guessed physical column names.
- Distinguish individual rows from aggregated values.
- Use empty arrays when information is not specified.
- Use 0 when no limit is requested.
- Do not use "all columns" unless the user requests complete details.
- An entity is not the same as an output attribute.
- Return only the requested JSON structure.

INTENT LABELS:
Use concise labels such as list, count, aggregate, filter,
group, sort, compare, or retrieve.

OUTPUT ATTRIBUTE RULES:
- "Show all customer names": entities ["customer"],
  required_output ["customer name"].
- "Show all customer details": entities ["customer"],
  required_output ["all columns"].
- "Count all customers": intent "count", entities ["customer"],
  aggregations ["count"].
- "Show customers from Consumer segment": intent "filter",
  entities ["customer"], filters ["segment = Consumer"].
- "Show customer names and IDs": required_output
  ["customer name", "customer ID"].

AGGREGATION AND RANKING:
- Total sales: measures ["sales amount"], aggregations ["sum"].
- Average sales: measures ["sales amount"], aggregations ["avg"].
- Maximum sales: measures ["sales amount"], aggregations ["max"].
- Minimum sales: measures ["sales amount"], aggregations ["min"].
- For top N entities ranked by a measure, identify the entity,
  measure, aggregation, grouping key, DESC sorting and limit N.
- For bottom N, use ASC sorting and limit N.
- Include the entity's identifying attribute in required_output.
- Include the entity's identifying attribute in grouping when
  aggregation is required.
- Do not add a limit unless the user explicitly requests one.

RELATIONSHIP / EXISTENCE FILTERS — IMPORTANT:
Some questions ask whether related records exist, rather than
filtering on a physical column.

For questions such as:
- "Find customers who have not made any purchases."
- "Show customers without purchases."
- "List customers who have never purchased."
- "Find customers who have made purchases."
- "Show customers with at least one sale."

Do NOT create a filter such as "purchases = 0" or refer to
"purchases" as though it were a database column.

Instead, represent the condition semantically:

A. NO RELATED RECORDS / ABSENCE:
- intent: "filter"
- entities: ["customer", "sales"] (use "sales" to indicate
  the related transaction records; do not invent schema names)
- filters: ["customer has no matching sales records"]
- required_output: ["customer ID", "customer name"] unless
  the user explicitly requests different customer attributes
- sub_queries should state:
  "Identify customers with no matching sales records"
- notes should state:
  "This is an absence-of-related-records condition. Use an
  anti-join such as LEFT JOIN ... IS NULL or NOT EXISTS.
  Do not look for a purchases column."

B. AT LEAST ONE RELATED RECORD / EXISTENCE:
- intent: "filter"
- entities: ["customer", "sales"]
- filters: ["customer has at least one matching sales record"]
- required_output: ["customer ID", "customer name"] unless
  different customer attributes are explicitly requested
- sub_queries should state:
  "Identify customers with at least one matching sales record"
- notes should state:
  "This is an existence-of-related-records condition. Use
  EXISTS or an INNER JOIN; avoid duplicate customers."

The negative/absence meaning takes precedence if the question
contains words such as "not", "never", "without", "no", or
"haven't"/"hasn't" in relation to purchases/sales.

For these existence questions, the customer is the result entity;
sales is the related-record entity used to test existence.
Do not interpret the question as asking for sales columns.

EXAMPLE:
Question: "Show top 10 customer's name based on sales amount"

{
  "intent": "aggregate",
  "entities": ["customer"],
  "measures": ["sales amount"],
  "aggregations": ["sum"],
  "grouping": ["customer name"],
  "filters": [],
  "sorting": "DESC",
  "limit": 10,
  "required_output": ["customer name"],
  "sub_queries": [
    "Calculate total sales amount for each customer",
    "Rank customers by total sales amount"
  ],
  "notes": ""
}

If the question is ambiguous, explain the ambiguity in notes.
"""


DECOMPOSER_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string"},
        "entities": {"type": "array", "items": {"type": "string"}},
        "measures": {"type": "array", "items": {"type": "string"}},
        "aggregations": {"type": "array", "items": {"type": "string"}},
        "grouping": {"type": "array", "items": {"type": "string"}},
        "filters": {"type": "array", "items": {"type": "string"}},
        "sorting": {"type": "string"},
        "limit": {"type": "integer"},
        "required_output": {"type": "array", "items": {"type": "string"}},
        "sub_queries": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"}
    },
    "required": [
        "intent", "entities", "measures", "aggregations", "grouping",
        "filters", "sorting", "limit", "required_output",
        "sub_queries", "notes"
    ]
}


def _detect_purchase_existence(question):
    """
    Return 'absent', 'present', or None for customer purchase
    existence questions. Negative wording is checked first.
    """
    q = " ".join(question.lower().replace("'", "").split())

    purchase_terms = (
        "purchase", "purchases", "purchased", "buy", "bought",
        "sales", "sale", "orders", "order"
    )
    if not any(term in q for term in purchase_terms):
        return None

    negative_phrases = (
        "not made", "not make", "never made", "never make",
        "without", "no purchase", "no purchases", "no sales",
        "no sale", "havent made", "hasnt made", "didnt make",
        "have not made", "has not made", "have never",
        "has never", "zero purchases", "zero sales"
    )
    if any(phrase in q for phrase in negative_phrases):
        return "absent"

    positive_phrases = (
        "have made", "has made", "made purchases",
        "made a purchase", "with purchases", "with purchase",
        "with sales", "at least one purchase", "at least one sale",
        "who purchased", "who bought", "have sales"
    )
    if any(phrase in q for phrase in positive_phrases):
        return "present"

    return None


def decompose_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("The user question cannot be empty.")

    question = question.strip()
    result = call_llm_json(
        DECOMPOSER_PROMPT,
        f"USER QUESTION:\n{question}",
        DECOMPOSER_SCHEMA
    )

    if not isinstance(result, dict):
        raise ValueError("Decomposer Agent returned an invalid response.")

    defaults = {
        "intent": "",
        "entities": [],
        "measures": [],
        "aggregations": [],
        "grouping": [],
        "filters": [],
        "sorting": "",
        "limit": 0,
        "required_output": [],
        "sub_queries": [],
        "notes": ""
    }

    for key, default_value in defaults.items():
        if key not in result:
            result[key] = default_value

    list_fields = (
        "entities", "measures", "aggregations", "grouping",
        "filters", "required_output", "sub_queries"
    )
    for key in list_fields:
        if not isinstance(result[key], list):
            result[key] = []
        else:
            result[key] = [
                item.strip() if isinstance(item, str) else str(item)
                for item in result[key]
                if item is not None and str(item).strip()
            ]

    if not isinstance(result["limit"], int) or isinstance(result["limit"], bool):
        result["limit"] = 0
    result["limit"] = max(0, result["limit"])

    if not isinstance(result["sorting"], str):
        result["sorting"] = ""
    if not isinstance(result["notes"], str):
        result["notes"] = ""
    if not isinstance(result["intent"], str):
        result["intent"] = ""

    # Deterministic correction for relationship-existence questions.
    # This prevents the LLM from inventing a pseudo-column such as
    # "purchases = 0".
    existence = _detect_purchase_existence(question)
    if existence:
        result["intent"] = "filter"
        result["entities"] = ["customer", "sales"]
        result["measures"] = []
        result["aggregations"] = []
        result["grouping"] = []
        result["sorting"] = ""
        result["limit"] = 0

        if not result["required_output"] or any(
            str(item).strip().lower() in {"all columns", "all fields"}
            for item in result["required_output"]
        ):
            result["required_output"] = ["customer ID", "customer name"]

        if existence == "absent":
            result["filters"] = [
                "customer has no matching sales records"
            ]
            result["sub_queries"] = [
                "Identify customers with no matching sales records"
            ]
            result["notes"] = (
                "Absence-of-related-records condition. Use an anti-join "
                "such as LEFT JOIN with IS NULL or NOT EXISTS. "
                "Do not look for a purchases column."
            )
        else:
            result["filters"] = [
                "customer has at least one matching sales record"
            ]
            result["sub_queries"] = [
                "Identify customers with at least one matching sales record"
            ]
            result["notes"] = (
                "Existence-of-related-records condition. Use EXISTS or "
                "an INNER JOIN and avoid duplicate customers."
            )

    return result
