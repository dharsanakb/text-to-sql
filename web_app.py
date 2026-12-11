"""Full-screen web UI for AgentSQL.

A tiny stdlib HTTP server serves index.html and exposes the existing agent
pipeline as JSON endpoints. No extra dependencies beyond the project's own
requirements are needed.
"""

import io
import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from agents.refiner_agent import execute_readonly
from database import create_database, extract_schema
from pipeline import run_pipeline

HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", 8501))
ROOT = os.path.dirname(os.path.abspath(__file__))

JOBS = {}
JOBS_LOCK = threading.Lock()


def build_connection(files):
    uploaded = []
    for item in files:
        buffer = io.BytesIO(str(item.get("content", "")).encode("utf-8"))
        buffer.name = item.get("name", "upload.csv")
        uploaded.append(buffer)
    return create_database(uploaded)


def run_job(job_id, payload):
    job = JOBS[job_id]
    try:
        job["step"] = "Building the in-memory database"
        conn = build_connection(payload.get("files", []))
        job["conn"] = conn
        schema = extract_schema(conn)

        job["step"] = "Agents are reasoning over the schema"
        result = run_pipeline(payload.get("question", ""), schema, conn)

        job["result"] = result
        job["state"] = "done"
        job["step"] = "Complete"
    except Exception as error:
        job["state"] = "error"
        job["error"] = str(error)
        job["step"] = "Failed"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _send_file(self, name, content_type):
        with open(os.path.join(ROOT, name), "rb") as handle:
            body = handle.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            return self._send_file("index.html", "text/html; charset=utf-8")

        if path.startswith("/api/status/"):
            job_id = path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                return self._send_json(404, {"error": "Unknown job."})
            return self._send_json(200, {
                "state": job["state"],
                "step": job["step"],
                "result": job["result"],
                "error": job["error"],
            })

        return self._send_json(404, {"error": "Not found."})

    def do_POST(self):
        path = urlparse(self.path).path
        payload = self._read_json()

        if path == "/api/schema":
            try:
                conn = build_connection(payload.get("files", []))
                schema = extract_schema(conn)
                conn.close()
                return self._send_json(200, {"schema": schema})
            except Exception as error:
                return self._send_json(400, {"error": str(error)})

        if path == "/api/query":
            job_id = uuid.uuid4().hex
            with JOBS_LOCK:
                JOBS[job_id] = {
                    "state": "running",
                    "step": "Queued",
                    "result": None,
                    "error": None,
                    "conn": None,
                }
            threading.Thread(
                target=run_job, args=(job_id, payload), daemon=True
            ).start()
            return self._send_json(202, {"job_id": job_id})

        if path == "/api/execute":
            with JOBS_LOCK:
                job = JOBS.get(payload.get("job_id", ""))
            if not job or not job.get("result"):
                return self._send_json(400, {"error": "No query to execute."})
            try:
                with JOBS_LOCK:
                    columns, rows = execute_readonly(
                        job["conn"], job["result"]["sql"], row_limit=100
                    )
                return self._send_json(200, {
                    "columns": columns,
                    "rows": [list(row) for row in rows],
                })
            except Exception as error:
                return self._send_json(400, {"error": str(error)})

        return self._send_json(404, {"error": "Not found."})


if __name__ == "__main__":
    print(f"AgentSQL UI running at http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
