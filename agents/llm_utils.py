
import json
import os
import time
import ollama


# Override with the OLLAMA_MODEL environment variable when a different
# local model is installed (for example: $env:OLLAMA_MODEL = "llama3.2:1b").
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b")

# Optional host override, useful when the default Ollama server has a broken
# GPU backend (for example: $env:OLLAMA_HOST = "http://127.0.0.1:11436").
OLLAMA_HOST = os.environ.get("OLLAMA_HOST")
CLIENT = ollama.Client(host=OLLAMA_HOST) if OLLAMA_HOST else ollama.Client()

# Controlled generation settings
GENERATION_OPTIONS = {
    "temperature": 0.0,
    "repeat_penalty": 1.1,
    "repeat_last_n": 64,
    "num_predict": 512,
    "num_ctx": 4096
}

# Retry twice for incomplete or invalid responses
MAX_RETRIES = 2


def is_repetition_error(error):
    """
    Identify Ollama token repetition / generation abort errors.
    """

    error_message = str(error).lower()

    repetition_terms = [
        "token repeat limit",
        "prediction aborted",
        "repetition limit",
        "repeat limit reached"
    ]

    return any(
        term in error_message
        for term in repetition_terms
    )


def parse_json_response(content):
    """
    Parse and validate the JSON response returned by Ollama.
    """

    if not content or not content.strip():
        raise ValueError(
            "Ollama returned an empty response."
        )

    content = content.strip()

    # Remove accidental Markdown code fences
    if content.startswith("```"):

        lines = content.splitlines()

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]

        content = "\n".join(lines).strip()

    try:
        result = json.loads(content)

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Invalid JSON returned by Ollama: {content[:500]}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError(
            "LLM response must be a JSON object."
        )

    return result


def call_llm_json(system_prompt, user_prompt, response_schema):

    print(
        f"\n[LLM] Starting request using {MODEL_NAME}",
        flush=True
    )

    last_error = None

    for attempt in range(MAX_RETRIES + 1):

        start_time = time.perf_counter()

        try:

            options = GENERATION_OPTIONS.copy()

            # Increase output budget on retries.
            # Do not reduce num_predict when JSON is incomplete.
            if attempt == 1:

                options["num_predict"] = 768
                options["temperature"] = 0.0

                print(
                    "[LLM] Retry 1: Increasing output token budget.",
                    flush=True
                )

            elif attempt == 2:

                options["num_predict"] = 1024
                options["temperature"] = 0.0
                options["repeat_penalty"] = 1.15

                print(
                    "[LLM] Retry 2: Using expanded output budget.",
                    flush=True
                )

            response = CLIENT.chat(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                format=response_schema,
                options=options,
                stream=False
            )

            elapsed = time.perf_counter() - start_time

            print(
                f"[LLM] Response received in {elapsed:.2f}s",
                flush=True
            )

            # Detect output stopped because of token limit
            done_reason = getattr(
                response,
                "done_reason",
                None
            )

            if done_reason == "length":
                raise ValueError(
                    "Ollama response was truncated because "
                    "the output token limit was reached."
                )

            content = response.message.content

            result = parse_json_response(content)

            print(
                "[LLM] JSON response validated successfully.",
                flush=True
            )

            return result

        except Exception as error:

            elapsed = time.perf_counter() - start_time

            last_error = error

            print(
                f"[LLM ERROR] Attempt {attempt + 1} failed "
                f"after {elapsed:.2f}s: {error}",
                flush=True
            )

            retryable = (
                is_repetition_error(error)
                or isinstance(error, ValueError)
            )

            if retryable and attempt < MAX_RETRIES:

                print(
                    "[LLM] Retrying generation.",
                    flush=True
                )

                continue

            raise

    raise RuntimeError(
        f"LLM generation failed after all retries: {last_error}"
    )
