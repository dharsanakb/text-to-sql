
from agents.decomposer_agent import decompose_question
from agents.selector_agent import select_schema
from agents.refiner_agent import refine_sql
from llm_generator import generate_sql

import traceback


def run_pipeline(question, schema, conn):

    try:

        # ==========================================
        # AGENT 1: DECOMPOSER
        # ==========================================

        print(
            "\n===== DECOMPOSER STARTED =====",
            flush=True
        )

        intent = decompose_question(question)

        print(
            "DECOMPOSER OUTPUT:",
            intent,
            flush=True
        )

        print(
            "===== DECOMPOSER COMPLETED =====",
            flush=True
        )

        if not intent:

            return {
                "answerable": False,
                "explanation": (
                    "Decomposer Agent could not understand "
                    "the user's question."
                )
            }

        # ==========================================
        # AGENT 2: SELECTOR
        # ==========================================

        print(
            "\n===== SELECTOR STARTED =====",
            flush=True
        )

        selection = select_schema(
            question,
            intent,
            schema
        )

        print(
            "SELECTOR OUTPUT:",
            selection,
            flush=True
        )

        print(
            "===== SELECTOR COMPLETED =====",
            flush=True
        )

        if not selection["selected_tables"]:

            return {
                "answerable": False,
                "explanation": (
                    "Selector Agent could not identify "
                    "relevant database tables."
                ),
                "intent": intent,
                "selection": selection
            }

        if not selection["selected_columns"]:

            return {
                "answerable": False,
                "explanation": (
                    "Selector Agent could not identify "
                    "valid database columns. "
                    "Please clarify the requested attributes."
                ),
                "intent": intent,
                "selection": selection
            }

        # ==========================================
        # SQL GENERATOR
        # ==========================================

        print(
            "\n===== SQL GENERATOR STARTED =====",
            flush=True
        )

        generated = generate_sql(
            question,
            intent,
            selection["selected_schema"]
        )

        print(
            "SQL GENERATOR OUTPUT:",
            generated,
            flush=True
        )

        print(
            "===== SQL GENERATOR COMPLETED =====",
            flush=True
        )

        if not isinstance(generated, dict):

            return {
                "answerable": False,
                "explanation": (
                    "SQL Generator returned an invalid response."
                ),
                "intent": intent,
                "selection": selection
            }

        if not generated.get("answerable", False):

            return {
                "answerable": False,
                "explanation": generated.get(
                    "explanation",
                    "SQL Generator could not generate a valid query."
                ),
                "intent": intent,
                "selection": selection,
                "generation": generated
            }

        initial_sql = generated.get("sql", "")

        if not initial_sql:

            return {
                "answerable": False,
                "explanation": (
                    "SQL Generator did not return a SQL query."
                ),
                "intent": intent,
                "selection": selection,
                "generation": generated
            }

        # ==========================================
        # AGENT 3: REFINER
        # ==========================================

        print(
            "\n===== REFINER STARTED =====",
            flush=True
        )

        refined = refine_sql(
            question=question,
            schema=selection["selected_schema"],
            initial_sql=initial_sql,
            initial_explanation=generated.get(
                "explanation", ""
            ),
            conn=conn,
            max_attempts=2
        )

        print(
            "REFINER OUTPUT:",
            refined,
            flush=True
        )

        print(
            "===== REFINER COMPLETED =====",
            flush=True
        )

        if not isinstance(refined, dict):

            return {
                "answerable": False,
                "explanation": (
                    "Refiner Agent returned an invalid response."
                ),
                "intent": intent,
                "selection": selection,
                "generation": generated
            }

        # ==========================================
        # FINAL VALIDATION
        # ==========================================

        final_sql = refined.get("sql", "")

        if not final_sql:

            return {
                "answerable": False,
                "explanation": (
                    "Refiner Agent did not return a final SQL query."
                ),
                "intent": intent,
                "selection": selection,
                "generation": generated,
                "refinement": refined
            }

        if not refined.get("validated", False):

            return {
                "answerable": False,
                "explanation": (
                    "SQL failed validation. "
                    "Query execution is not permitted."
                ),
                "intent": intent,
                "selection": selection,
                "generation": generated,
                "refinement": refined,
                "sql": final_sql,
                "validated": False
            }

        # ==========================================
        # SUCCESSFUL PIPELINE
        # ==========================================

        print(
            "\n===== PIPELINE COMPLETED SUCCESSFULLY =====",
            flush=True
        )

        return {
            "answerable": True,
            "intent": intent,
            "selection": selection,
            "generation": generated,
            "refinement": refined,
            "sql": final_sql,
            "explanation": (
                refined.get("explanation")
                or generated.get("explanation")
                or "SQL query generated and validated."
            ),
            "validated": True
        }

    except Exception as error:

        print(
            "\n===== AGENT PIPELINE ERROR =====",
            flush=True
        )

        print(
            str(error),
            flush=True
        )

        traceback.print_exc()

        return {
            "answerable": False,
            "explanation": (
                f"Agent pipeline failed: {str(error)}"
            )
        }
