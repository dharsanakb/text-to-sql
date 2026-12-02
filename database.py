import sqlite3
import pandas as pd
import re
import json

def clean_table_name(filename):
    name = filename.rsplit(".", 1)[0].lower()
    name = re.sub(r"\W+", "_", name).strip("_")

    if not name:
        name = "uploaded_table"

    if name[0].isdigit():
        name = "table_" + name

    return name


def create_database(uploaded_files):
    # check_same_thread=False lets a web backend create the database in one
    # worker thread and execute queries from another request thread.
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    used_names = set()

    for file in uploaded_files:
        table_name = clean_table_name(file.name)
        original_name = table_name
        counter = 1

        while table_name in used_names:
            table_name = f"{original_name}_{counter}"
            counter += 1

        df = pd.read_csv(file)
        df.columns = df.columns.astype(str).str.strip()

        if df.empty or len(df.columns) == 0:
            continue

        if not all(col for col in df.columns):
            raise ValueError("Invalid or empty column names.")

        if not df.columns.is_unique:
            raise ValueError("Duplicate column names found.")

        df.to_sql(
            table_name,
            conn,
            index=False,
            if_exists="replace"
        )

        used_names.add(table_name)

    if not used_names:
        conn.close()
        raise ValueError("No valid CSV data found.")

    return conn



def extract_schema(conn):
    cursor = conn.cursor()

    tables = cursor.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
    """).fetchall()

    schema_parts = []
    table_columns = {}

    for (table_name,) in tables:
        columns = cursor.execute(
            f'PRAGMA table_info("{table_name}")'
        ).fetchall()

        table_columns[table_name] = []

        schema_parts.append(f"\nTable: {table_name}")
        schema_parts.append("Columns:")

        for column in columns:
            column_name = column[1]
            column_type = column[2] or "UNKNOWN"

            table_columns[table_name].append(column_name)

            schema_parts.append(
                f"- {column_name} ({column_type})"
            )

    schema_parts.append("\nCandidate Relationships:")
    schema_parts.append(
        "These are inferred from identical column names. "
        "They are not confirmed foreign-key relationships."
    )

    candidates = []

    table_names = list(table_columns.keys())

    for i, left_table in enumerate(table_names):
        for right_table in table_names[i + 1:]:
            common_columns = (
                set(table_columns[left_table])
                & set(table_columns[right_table])
            )

            for column_name in sorted(common_columns):
                candidates.append(
                    f"- {left_table}.{column_name} = "
                    f"{right_table}.{column_name} "
                    "(inferred, not verified)"
                )

    if candidates:
        schema_parts.extend(candidates)
    else:
        schema_parts.append("- No candidate relationships found.")

    return "\n".join(schema_parts)


def schema_to_json(schema):
    return json.dumps(schema, indent=4)