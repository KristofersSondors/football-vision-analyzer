import http.client
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np


def test_local_review_server_rejects_rebinding_host_and_cross_origin(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/review_ball_annotations.py"
    spec = importlib.util.spec_from_file_location("review_server_audit", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Store:
        def session_payload(self):
            return {"progress": {"total": 0}}

    server = ThreadingHTTPServer(("127.0.0.1", 0), module._handler_factory(Store(), tmp_path, "secret"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        connection.request("GET", "/api/session")
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["review_token"] == "secret"
        connection.close()
        for headers in ({"Host": "attacker.example"}, {"Origin": "https://attacker.example"}):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            connection.request("GET", "/api/session", headers=headers)
            response = connection.getresponse()
            assert response.status == 403
            assert b"secret" not in response.read()
            connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_contrast_view_preserves_image_dimensions_and_original_file(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/review_ball_annotations.py"
    spec = importlib.util.spec_from_file_location("review_server_contrast", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pixels = np.tile(np.arange(64, dtype=np.uint8), (48, 1))
    source = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
    path = tmp_path / "frame.jpg"
    assert cv2.imwrite(str(path), source)
    original_bytes = path.read_bytes()

    class Store:
        def image_path(self, image_id):
            assert image_id == 1
            return path

    server = ThreadingHTTPServer(("127.0.0.1", 0), module._handler_factory(Store(), tmp_path, "secret"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        connection.request("GET", "/api/images/1?enhanced=1")
        response = connection.getresponse()
        enhanced = response.read()
        assert response.status == 200
        assert response.getheader("Content-Type") == "image/jpeg"
        decoded = cv2.imdecode(np.frombuffer(enhanced, np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == source.shape
        assert enhanced != original_bytes
        assert path.read_bytes() == original_bytes
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
