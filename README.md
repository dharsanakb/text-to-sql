# AgentSQL: Multi-Agent Text-to-SQL

Upload CSV files, ask a question in plain English, and get a SQLite query back. AgentSQL runs a multi-agent pipeline on a **local LLM through [Ollama](https://ollama.com)**, so no cloud API key is needed.

## Features

- **Natural language to SQL** for any CSV dataset, with no domain-specific setup
- **Multiple CSV files**, each loaded as its own table
- **Schema preview** with candidate join relationships inferred from matching column names
- **Self-correction:** queries that fail validation or a test run are sent back to the model for repair (up to 2 attempts)
- **Read-only execution** with a result preview of up to 100 rows
- **Web UI** with drag-and-drop upload and SQL download, served by Python's standard library

## How It Works

```mermaid
flowchart LR
    A[CSV files] --> B[(In-memory SQLite)]
    B --> C[Schema extraction]
    Q[Question] --> D[1. Decomposer]
    D --> S[2. Selector]
    C --> S
    S --> G[3. SQL Generator]
    G --> R[4. Refiner]
    R --> O[Validated SQL]
    O --> X[Run and preview results]
```

| Stage | File | Responsibility |
|---|---|---|
| Decomposer | `agents/decomposer_agent.py` | Turns the question into structured intent: measures, filters, grouping, sorting, limit |
| Selector | `agents/selector_agent.py` | Picks the relevant tables, columns and joins, checking the model's choices against the real schema |
| Generator | `llm_generator.py` | Writes one SQLite `SELECT`. Simple listing requests are built without calling the model |
| Refiner | `agents/refiner_agent.py` | Validates the SQL, test-runs it, and asks the model to fix failures |

The generator also post-processes the model's SQL: it maps misspelled or invented identifiers to real columns, adds a requested `GROUP BY` or `LIMIT` if missing, and removes some unrequested limits.

## Tech Stack

- **Python** (backend and HTTP server)
- **Ollama** with `qwen2.5-coder:3b` by default
- **SQLite** (in memory)
- **pandas** for CSV loading
- **sqlglot** for SQL parsing and validation
- **HTML, CSS and JavaScript** (single-page frontend)

## Getting Started

### Prerequisites

- Python 3.11 or newer (the read-only executor relies on `set_authorizer(None)`, added in 3.11)
- [Ollama](https://ollama.com/download), installed and running

### Installation

```bash
git clone https://github.com/dharsanakb/text-to-sql.git
cd text-to-sql

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
ollama pull qwen2.5-coder:3b
```

### Run

```bash
python web_app.py
```

Open <http://127.0.0.1:8501> in your browser. Press `Ctrl + C` in the terminal to stop the server.

### Configuration

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5-coder:3b` | Ollama model used by all agents |
| `OLLAMA_HOST` | Ollama's default | Address of the Ollama server |

```bash
# macOS / Linux
OLLAMA_MODEL=llama3.2:1b python web_app.py
```

```powershell
# Windows PowerShell
$env:OLLAMA_MODEL = "llama3.2:1b"
python web_app.py
```

The web server's address is fixed at `127.0.0.1:8501`. To change it, edit `HOST` and `PORT` in `web_app.py`.

The model name shown in the UI sidebar is fixed text and does not change with `OLLAMA_MODEL`.

## Usage

1. Drop one or more UTF-8 CSV files into the upload area.
2. Open **Detected schema and relationships** to check tables and columns.
3. Type a question and click **Generate SQL** (or press `Ctrl + Enter`).
4. Review the SQL, then run it or copy it.

### Example

`customers.csv`

```csv
customer_id,customer_name
1,Asha
2,Ravi
```

`orders.csv`

```csv
order_id,customer_id,amount
101,1,500
102,1,250
103,2,900
```

Question: *Find the total amount for each customer.*

An expected query looks like this (model output can differ):

```sql
SELECT c."customer_name", SUM(o."amount") AS total_amount
FROM "customers" c
JOIN "orders" o ON c."customer_id" = o."customer_id"
GROUP BY c."customer_name";
```

### Tips

- Give join columns the **same name** in both files. Relationships are only inferred this way.
- Use descriptive column names, and refer to them in your question.
- Table names come from file names: `Sales Data.csv` becomes `sales_data`.

## API Reference

| Method | Endpoint | Body | Response |
|---|---|---|---|
| `POST` | `/api/schema` | `{"files": [{"name", "content"}]}` | `{"schema"}` |
| `POST` | `/api/query` | `{"question", "files"}` | `{"job_id"}` (202) |
| `GET` | `/api/status/<job_id>` | none | `{"state", "step", "result", "error"}` |
| `POST` | `/api/execute` | `{"job_id"}` | `{"columns", "rows"}` |

`content` is the CSV text. `state` is `running`, `done` or `error`. A `done` job can still have `result.answerable` set to `false`, with the reason in `result.explanation`.

## Project Structure

```
text-to-sql/
├── agents/
│   ├── __init__.py
│   ├── decomposer_agent.py
│   ├── selector_agent.py
│   ├── refiner_agent.py
│   └── llm_utils.py       # Ollama client, JSON parsing, retries
├── database.py            # CSV loading and schema extraction
├── llm_generator.py       # SQL generation and repair
├── pipeline.py            # Agent orchestration
├── sql_validator.py       # sqlglot safety checks
├── web_app.py             # HTTP server and API
├── index.html             # Frontend
└── requirements.txt
```

## Safety

Generated SQL is restricted in layers: the generator accepts only a single `SELECT`, `sqlglot` rejects other operations, and execution uses `PRAGMA query_only` with a SQLite authorizer. Data lives in memory and is lost when the server stops.

The server listens only on `127.0.0.1`, so other devices on your network cannot reach it. It has no authentication, so add some before exposing it more widely.

## Contributing

1. Fork the repository.
2. Create a branch: `git checkout -b feature/your-feature`
3. Commit your changes and open a pull request.