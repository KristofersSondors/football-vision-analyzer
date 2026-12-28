"""Serve an isolated active-ball control desk on loopback only."""
from __future__ import annotations

import argparse
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from football_vision.tracking.control_review import ActiveBallReviewStore, StaleRevision


def handler_factory(store, static_dir, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, status=200, content_type="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def local(self):
            hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if (self.headers.get("Host", "").lower() not in hosts
                    or self.headers.get("Origin") not in (None, *[f"http://{x}" for x in hosts])):
                self.send({"error": "Local review origin required"}, 403)
                return False
            return True

        def do_GET(self):
            if not self.local():
                return
            path = urlparse(self.path).path
            try:
                if path == "/api/session":
                    self.send({**store.session_payload(), "token": token})
                elif path.startswith("/api/frames/"):
                    self.send(store.frame_bytes(int(path.removeprefix("/api/frames/"))),
                              content_type="image/jpeg")
                elif path in {"/", "/index.html", "/app.js", "/styles.css"}:
                    name = "index.html" if path == "/" else path[1:]
                    mime = {"html": "text/html", "js": "application/javascript", "css": "text/css"}
                    self.send((static_dir / name).read_bytes(), content_type=mime[name.split(".")[-1]])
                else:
                    self.send({"error": "Page not found"}, 404)
            except (ValueError, KeyError, RuntimeError) as exc:
                self.send({"error": str(exc)}, 400)

        def do_POST(self):
            if not self.local():
                return
            if not secrets.compare_digest(self.headers.get("X-Review-Token", ""), token):
                self.send({"error": "Invalid review token"}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Request is empty or too large")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise TypeError("Request must be an object")
                path = urlparse(self.path).path
                if path == "/api/control":
                    self.send(store.save(payload))
                elif path == "/api/export":
                    self.send(store.export(payload.get("revision")))
                else:
                    self.send({"error": "API route not found"}, 404)
            except StaleRevision as exc:
                self.send({"error": str(exc)}, 409)
            except (ValueError, TypeError, KeyError, RuntimeError) as exc:
                self.send({"error": str(exc)}, 400)
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    store = ActiveBallReviewStore(args.job, args.session_dir, args.config)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_factory(
        store, Path(__file__).resolve().parents[1] / "frontend/active-ball", secrets.token_urlsafe(24)))
    print(f"Active-ball desk: http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
