
import streamlit as st
import pandas as pd

from database import create_database, extract_schema
from pipeline import run_pipeline
from agents.refiner_agent import execute_readonly


st.set_page_config(
    page_title="AgentSQL",
    layout="wide"
)

st.title("AgentSQL")

st.subheader(
    "Multi-Agent Natural Language to SQL System"
)

st.write(
    "Ask questions in English and generate SQL "
    "using collaborative AI agents powered by Ollama."
)

st.divider()


st.header("1. Upload CSV Dataset")

uploaded_files = st.file_uploader(
    "Choose CSV files",
    type=["csv"],
    accept_multiple_files=True
)

if not uploaded_files:
    st.info("Upload a CSV dataset to continue.")
    st.stop()


try:

    conn = create_database(uploaded_files)

    schema = extract_schema(conn)

    st.success("Database created successfully!")

except Exception as error:

    st.error(f"Database error: {error}")
    st.stop()


st.header("2. Database Schema")

with st.expander("View tables and columns"):

    st.code(schema)


st.header("3. Ask Your Question")

question = st.text_area(
    "Enter your question",
    placeholder=(
        "Example: Find the entity with "
        "the highest total value."
    )
)


if st.button("Generate SQL", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        st.session_state.pop("pipeline_result", None)

        try:

            with st.spinner(
                "Agents are processing your question..."
            ):

                result = run_pipeline(
                    question,
                    schema,
                    conn
                )

            st.session_state.pipeline_result = result
            st.session_state.question = question

        except Exception as error:

            st.error(
                f"Agent pipeline failed: {error}"
            )


if "pipeline_result" in st.session_state:

    result = st.session_state.pipeline_result

    st.divider()
    st.header("4. Agent Execution Details")


    if "intent" in result:

        with st.expander(
            "Agent 1 - Decomposer Agent",
            expanded=True
        ):

            st.write(
                "Structured understanding of the user's question."
            )

            st.json(result["intent"])


    if "selection" in result:

        with st.expander(
            "Agent 2 - Selector Agent",
            expanded=True
        ):

            selection = result["selection"]

            st.write("Selected Tables")

            st.write(
                selection["selected_tables"]
            )

            st.write("Selected Columns")

            st.write(
                selection["selected_columns"]
            )

            st.write("Selected Candidate Joins")

            st.json(
                selection["selected_joins"]
            )

            st.write("Selection Notes")

            st.write(
                selection["notes"]
            )

            st.write("Selected Schema")

            st.code(
                selection["selected_schema"]
            )


    if "generation" in result:

        with st.expander(
            "SQL Generator",
            expanded=True
        ):

            st.write(
                result["generation"]["explanation"]
            )

            st.code(
                result["generation"]["sql"],
                language="sql"
            )


    if not result["answerable"]:

        st.warning(
            result["explanation"]
        )

    else:

        st.header("5. Refiner Agent")

        refinement = result["refinement"]

        if refinement["validated"]:

            st.success(
                refinement["validation_message"]
            )

        else:

            st.error(
                refinement["validation_message"]
            )

        st.write(
            f"Correction attempts: {refinement['attempts']}"
        )

        if refinement["correction_history"]:

            with st.expander("SQL Correction History"):

                for item in refinement["correction_history"]:

                    st.write(
                        f"Attempt {item['attempt']}"
                    )

                    st.write(
                        "Error:",
                        item["error"]
                    )

                    st.code(
                        item["corrected_sql"],
                        language="sql"
                    )

                    st.write(
                        item["explanation"]
                    )


        st.header("6. Final SQL Query")

        st.code(
            result["sql"],
            language="sql"
        )

        st.write(
            result["explanation"]
        )


        if refinement["validated"]:

            st.header("7. Execute SQL")

            if st.button("Execute SQL"):

                try:

                    columns, rows = execute_readonly(
                        conn,
                        result["sql"],
                        row_limit=100
                    )

                    df = pd.DataFrame(
                        rows,
                        columns=columns
                    )

                    st.header("8. Query Results")

                    st.success(
                        "SQL executed successfully!"
                    )

                    st.dataframe(
                        df,
                        use_container_width=True
                    )

                    st.caption(
                        "Maximum 100 rows displayed."
                    )

                except Exception as error:

                    st.error(
                        f"Execution failed: {error}"
                    )


st.divider()

st.caption(
    "AgentSQL | Multi-Agent Natural Language to SQL "
    "using Generative AI"
)
