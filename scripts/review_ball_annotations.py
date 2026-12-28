from __future__ import annotations

import argparse
import json
import mimetypes
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2

from football_vision.training.review import BallAnnotationReviewStore

MAX_REQUEST_BYTES = 64 * 1024
STATIC_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/app.js": "app.js",
    "/styles.css": "styles.css",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Review football-ball proposals in a local browser"
    )
    parser.add_argument(
        "--batch",
        type=Path,
        default=Path("data/annotations/ball-v1-train-amateur"),
        help="Ball annotation batch containing annotations.coco.json and images/",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-open", action="store_true", help="Do not open the browser automatically"
    )
    return parser


def _handler_factory(
    store: BallAnnotationReviewStore, static_dir: Path, review_token: str
) -> type[BaseHTTPRequestHandler]:
    class ReviewHandler(BaseHTTPRequestHandler):
        server_version = "FootballVisionReview/1.0"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_bytes(
            self,
            body: bytes,
            *,
            status: HTTPStatus = HTTPStatus.OK,
            content_type: str = "application/octet-stream",
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; "
                "style-src 'self'; script-src 'self'; object-src 'none'; "
                "base-uri 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def _send_json(
            self, value: object, *, status: HTTPStatus = HTTPStatus.OK
        ) -> None:
            body = (json.dumps(value, separators=(",", ":")) + "\n").encode("utf-8")
            self._send_bytes(
                body, status=status, content_type="application/json; charset=utf-8"
            )

        def _send_error_json(
            self, message: str, *, status: HTTPStatus = HTTPStatus.BAD_REQUEST
        ) -> None:
            self._send_json({"error": message}, status=status)

        def _read_json(self) -> dict[str, object]:
            raw_length = self.headers.get("Content-Length")
            try:
                length = int(raw_length or "0")
            except ValueError as exc:
                raise ValueError("Invalid request size") from exc
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValueError("Request body is empty or too large")
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Request body must be valid JSON") from exc
            if not isinstance(payload, dict):
                raise TypeError("Request body must be a JSON object")
            return payload

        def _check_write_token(self) -> bool:
            if secrets.compare_digest(
                self.headers.get("X-Review-Token", ""), review_token
            ):
                return True
            self._send_error_json("Invalid review token", status=HTTPStatus.FORBIDDEN)
            return False

        def _check_local_request(self) -> bool:
            # A loopback bind alone does not prevent DNS rebinding from a website.
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            host = self.headers.get("Host", "").lower()
            origin = self.headers.get("Origin")
            if host not in allowed or (origin and origin not in {f"http://{value}" for value in allowed}):
                self._send_error_json("Local review origin required", status=HTTPStatus.FORBIDDEN)
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_local_request():
                return
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path == "/api/session":
                payload = store.session_payload()
                payload["review_token"] = review_token
                self._send_json(payload)
                return
            if path.startswith("/api/images/"):
                raw_id = path.removeprefix("/api/images/")
                try:
                    image_path = store.image_path(int(raw_id))
                except (ValueError, KeyError):
                    self._send_error_json("Image not found", status=HTTPStatus.NOT_FOUND)
                    return
                enhanced = parse_qs(parsed.query).get("enhanced") == ["1"]
                if enhanced:
                    pixels = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                    if pixels is None:
                        self._send_error_json("Image could not be decoded", status=HTTPStatus.INTERNAL_SERVER_ERROR)
                        return
                    lab = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB)
                    lightness, green_red, blue_yellow = cv2.split(lab)
                    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
                    contrast = cv2.cvtColor(
                        cv2.merge((lightness, green_red, blue_yellow)), cv2.COLOR_LAB2BGR
                    )
                    encoded, buffer = cv2.imencode(".jpg", contrast, [cv2.IMWRITE_JPEG_QUALITY, 94])
                    if not encoded:
                        self._send_error_json("Enhanced image could not be encoded", status=HTTPStatus.INTERNAL_SERVER_ERROR)
                        return
                    self._send_bytes(buffer.tobytes(), content_type="image/jpeg", cache_control="no-store")
                    return
                content_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
                self._send_bytes(
                    image_path.read_bytes(),
                    content_type=content_type,
                    cache_control="no-store",
                )
                return
            static_name = STATIC_FILES.get(path)
            if static_name is None:
                self._send_error_json("Page not found", status=HTTPStatus.NOT_FOUND)
                return
            target = static_dir / static_name
            if not target.is_file():
                self._send_error_json(
                    "Review interface is incomplete", status=HTTPStatus.SERVICE_UNAVAILABLE
                )
                return
            content_type = mimetypes.guess_type(target.name)[0] or "text/plain"
            if content_type.startswith("text/") or content_type == "application/javascript":
                content_type += "; charset=utf-8"
            self._send_bytes(target.read_bytes(), content_type=content_type)

        def do_POST(self) -> None:
            if not self._check_local_request():
                return
            if not self._check_write_token():
                return
            path = unquote(urlparse(self.path).path)
            try:
                if path.startswith("/api/reviews/"):
                    image_id = int(path.removeprefix("/api/reviews/"))
                    payload = self._read_json()
                    result = store.save_review(
                        image_id,
                        visibility=str(payload.get("visibility", "")),
                        bbox=payload.get("bbox"),
                        source_annotation_id=payload.get("source_annotation_id"),
                        reinclude_excluded=payload.get("reinclude_excluded", False),
                        spare_balls=payload.get("spare_balls"),
                        play_state=payload.get("play_state"),
                        ball_context=payload.get("ball_context"),
                    )
                    self._send_json({"review": result, "progress": store.progress()})
                    return
                if path.startswith("/api/exclusions/"):
                    image_id = int(path.removeprefix("/api/exclusions/"))
                    payload = self._read_json()
                    result = store.exclude_frame(image_id, reason=payload.get("reason"))
                    self._send_json({"excluded": result, "progress": store.progress()})
                    return
                if path == "/api/out-of-frame-range":
                    payload = self._read_json()
                    if payload.get("confirmation") != "ACTIVE_BALL_OUTSIDE_PICTURE_ENTIRE_RANGE":
                        raise ValueError("Confirm that the ball is outside the picture for the entire interval")
                    result = store.save_out_of_frame_range(
                        payload.get("start_id"), payload.get("end_id")
                    )
                    self._send_json({"range": result, "progress": store.progress()})
                    return
                if path == "/api/finalize":
                    result = store.finalize()
                    self._send_json(result)
                    return
            except KeyError:
                self._send_error_json("Image not found", status=HTTPStatus.NOT_FOUND)
                return
            except (TypeError, ValueError) as exc:
                self._send_error_json(str(exc))
                return
            self._send_error_json("API route not found", status=HTTPStatus.NOT_FOUND)

    return ReviewHandler


def main() -> int:
    args = _parser().parse_args()
    if not 0 <= args.port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    project_root = Path(__file__).resolve().parents[1]
    static_dir = project_root / "frontend" / "annotation-review"
    if not static_dir.is_dir():
        raise ValueError(f"Review interface is missing: {static_dir}")
    store = BallAnnotationReviewStore(args.batch)
    review_token = secrets.token_urlsafe(24)
    handler = _handler_factory(store, static_dir, review_token)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Ball review is ready at {url}", flush=True)
    print("Press Ctrl+C when you are finished reviewing.", flush=True)
    if not args.no_open:
        threading.Timer(0.35, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"Ball review could not start: {exc}") from None
