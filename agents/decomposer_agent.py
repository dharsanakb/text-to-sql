from agents.llm_utils import call_llm_json


DECOMPOSER_PROMPT = """
You are the Decomposer Agent in a domain-independent
Natural Language to SQL system.

Your responsibility is to understand the user's question
and convert it into structured query intent.

Do NOT generate SQL.

Identify:
1. Main intent.
2. Entities or concepts involved.
3. Measures or numerical attributes requested.
4. Aggregations: COUNT, SUM, AVG, MIN, MAX.
5. Grouping attributes.
6. Filters and conditions.
7. Sorting requirements.
8. Explicit result limit.
9. Required output attributes.
10. Logical sub-questions, if needed.

IMPORTANT RULES:

1. Do not assume a particular dataset or business domain.
2. Do not assume the database contains customers, sales,
   students, employees, patients, or any specific entity.
3. Describe requested attributes using semantic names.
4. Do not invent physical table names or column names.
5. The database schema will be provided to the Selector Agent.
6. Distinguish row-level filters from aggregate conditions.
7. Represent relationship-existence conditions semantically.
8. Use empty arrays when information is not specified.
9. Set limit to 0 when no limit is requested.
10. Do not request all columns unless the user explicitly
    requests complete records.
11. Include identifying attributes when ranking or grouping
    entities.
12. Preserve the meaning of the original question.
13. If the question is ambiguous, explain it in notes.

Examples:

Question: Find the highest salary.
Intent: aggregate
Measures: ["salary"]
Aggregations: ["max"]

Question: Find the average age by department.
Intent: group
Measures: ["age"]
Aggregations: ["avg"]
Grouping: ["department"]

Question: List records where status is inactive.
Intent: filter
Filters: ["status = inactive"]

Question: Find entities without related records.
Intent: filter
Filters: ["absence of related records"]

Question: Show the top 5 products by rating.
Intent: sort
Measures: ["rating"]
Sorting: "rating descending"
Limit: 5

Return only the JSON structure.
"""


DECOMPOSER_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string"
        },
        "entities": {
            "type": "array",
            "items": {"type": "string"}
        },
        "measures": {
            "type": "array",
            "items": {"type": "string"}
        },
        "aggregations": {
            "type": "array",
            "items": {"type": "string"}
        },
        "grouping": {
            "type": "array",
            "items": {"type": "string"}
        },
        "filters": {
            "type": "array",
            "items": {"type": "string"}
        },
        "sorting": {
            "type": "string"
        },
        "limit": {
            "type": "integer"
        },
        "required_output": {
            "type": "array",
            "items": {"type": "string"}
        },
        "sub_queries": {
            "type": "array",
            "items": {"type": "string"}
        },
        "notes": {
            "type": "string"
        }
    },
    "required": [
        "intent",
        "entities",
        "measures",
        "aggregations",
        "grouping",
        "filters",
        "sorting",
        "limit",
        "required_output",
        "sub_queries",
        "notes"
    ]
}


def decompose_question(question):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("The question cannot be empty.")

    result = call_llm_json(
        DECOMPOSER_PROMPT,
        f"USER QUESTION:\n{question.strip()}",
        DECOMPOSER_SCHEMA
    )

    if not isinstance(result, dict):
        raise ValueError(
            "Decomposer Agent returned an invalid response."
        )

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

    list_fields = [
        "entities",
        "measures",
        "aggregations",
        "grouping",
        "filters",
        "required_output",
        "sub_queries"
    ]

    for key, default in defaults.items():

        if key not in result:
            result[key] = default

    for key in list_fields:

        value = result.get(key)

        if not isinstance(value, list):
            result[key] = []

        else:
            result[key] = [
                str(item).strip()
                for item in value
                if item is not None and str(item).strip()
            ]

    if (
        not isinstance(result.get("limit"), int)
        or isinstance(result.get("limit"), bool)
    ):
        result["limit"] = 0

    result["limit"] = max(0, result["limit"])

    for key in ["intent", "sorting", "notes"]:

        if not isinstance(result.get(key), str):
            result[key] = ""

    return result