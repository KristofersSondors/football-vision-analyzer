"""Run the local training dashboard: python scripts/training_dashboard.py."""

import argparse
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from football_vision.training.dashboard import TrainingDashboard

ROOT = Path(__file__).resolve().parents[1]


def create_server(root=ROOT, port=8830):
    dashboard = TrainingDashboard(root)
    token = secrets.token_urlsafe(32)
    static = root / "frontend/training-dashboard"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, status=200, kind="application/json"):
            body = (
                json.dumps(data, allow_nan=False).encode() if kind == "application/json" else data
            )
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            return self.headers.get("Host", "").lower() in hosts and (
                not self.headers.get("Origin")
                or self.headers["Origin"] in {"http://" + host for host in hosts}
            )

        def do_GET(self):
            if not self.local():
                return self.send({"error": "Local dashboard access required"}, 403)
            path = urlparse(self.path).path
            if path == "/api/status":
                try:
                    return self.send(
                        {
                            **dashboard.snapshot(),
                            "token": token,
                            "application": "football-vision-training",
                        }
                    )
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    return self.send({"error": str(exc)}, 500)
            files = {
                "/": ("index.html", "text/html"),
                "/app.js": ("app.js", "text/javascript"),
                "/styles.css": ("styles.css", "text/css"),
            }
            if path in files:
                name, kind = files[path]
                return self.send((static / name).read_bytes(), kind=kind)
            self.send({"error": "Page not found"}, 404)

        def do_POST(self):
            if not self.local() or not secrets.compare_digest(
                self.headers.get("X-Dashboard-Token", ""), token
            ):
                return self.send(
                    {"error": "Refresh this local dashboard before starting training"}, 403
                )
            if self.path != "/api/start":
                return self.send({"error": "Action not found"}, 404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise TypeError("Invalid training request")
                result = dashboard.start(data.get("config_id"), data.get("epochs"))
                self.send(result, 202)
            except (ValueError, TypeError) as exc:
                self.send({"error": str(exc)}, 400)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8830)
    args = parser.parse_args()
    server = create_server(port=args.port)
    print(f"Training dashboard: http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()
