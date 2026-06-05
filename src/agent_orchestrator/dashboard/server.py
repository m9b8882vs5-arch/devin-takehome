from __future__ import annotations

import dataclasses
import os
from datetime import timedelta
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from agent_orchestrator.metrics.service import MetricsService
from agent_orchestrator.persistence.repository import Repository

_STATIC_DIR = Path(__file__).parent / "static"


def create_app(repo: Repository) -> Flask:
    """App factory. Accepts an initialised Repository; returns a configured Flask app.

    Separating construction from configuration makes the app testable without
    spinning up a real server: pass an in-memory Repository and use app.test_client().
    """
    app = Flask(__name__, static_folder=None)
    svc = MetricsService(repo)

    @app.route("/")
    def index():
        return send_from_directory(_STATIC_DIR, "index.html")

    @app.route("/api/metrics")
    def metrics():
        window_seconds = request.args.get("window_seconds", 3600.0, type=float)
        snap = svc.snapshot(window=timedelta(seconds=window_seconds))
        return jsonify(dataclasses.asdict(snap))

    return app


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Orchestrator metrics dashboard")
    parser.add_argument(
        "--db",
        default=os.getenv("ORCHESTRATOR_DB", "orchestrator.db"),
        help="SQLite DB path (default: $ORCHESTRATOR_DB or orchestrator.db)",
    )
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    r = Repository(args.db)
    r.initialize()
    flask_app = create_app(r)
    print(f"Dashboard running at http://{args.host}:{args.port}  (DB: {args.db})")
    flask_app.run(host=args.host, port=args.port, debug=False)
