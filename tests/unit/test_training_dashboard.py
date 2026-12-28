import http.client
import json
import runpy
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from football_vision.training.dashboard import TrainingDashboard, read_metrics


def test_metrics_skip_empty_and_nonfinite_rows(tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text(
        "epoch,step,val/precision,val/recall,val/mAP_50_95\n0,49,,,\n0,297,.99,.83,.60\n1,349,nan,,\n"
    )
    result = read_metrics(path)
    assert result["step"] == 350
    assert result["latest"]["epoch"] == 1
    assert len(result["validation"]) == 1
    assert result["validation"][0]["val/recall"] == 0.83


def test_start_refuses_concurrent_training(tmp_path):
    dashboard = TrainingDashboard(tmp_path)
    with (
        patch.object(dashboard, "active_processes", return_value=[{"pid": 123}]),
        pytest.raises(ValueError, match="already active"),
    ):
        dashboard.start("a", 2)
    assert not (tmp_path / "outputs").exists()


def test_launch_uses_fresh_output_preserves_original_and_does_not_use_shell(tmp_path):
    dashboard = TrainingDashboard(tmp_path)
    config_dir = tmp_path / "configs/training"
    config_dir.mkdir(parents=True)
    original = {
        "epochs": 2,
        "output_dir": "models/checkpoints/old",
        "resume": "old.ckpt",
        "experiment": {"name": "original", "noncommercial_research_only": True},
    }
    source = config_dir / "example.json"
    source.write_text(json.dumps(original))
    child = Mock(pid=123)
    child.poll.return_value = None
    with (
        patch.object(dashboard, "active_processes", return_value=[]),
        patch.object(
            dashboard,
            "configurations",
            return_value=[{"id": "example", "ready": True, "name": "original"}],
        ),
        patch("football_vision.training.dashboard.subprocess.Popen", return_value=child) as launch,
    ):
        result = dashboard.start("example", 3)
        config = json.loads(
            next((tmp_path / "outputs/training-dashboard/configs").glob("*.json")).read_text()
        )
        assert config["epochs"] == 3
        assert config["output_dir"] != original["output_dir"]
        assert config["run_test"] is False
        assert config["experiment"]["noncommercial_research_only"] is True
        assert "resume" not in config
        assert json.loads(source.read_text()) == original
        assert isinstance(launch.call_args.args[0], list)
        assert not launch.call_args.kwargs.get("shell", False)
        assert result["id"].startswith("dashboard-")
        with pytest.raises(ValueError, match="already active"):
            dashboard.start("example", 3)


def test_config_path_and_epoch_validation(tmp_path):
    dashboard = TrainingDashboard(tmp_path)
    with pytest.raises(ValueError, match="inside"):
        dashboard.resolve("../escape")
    with patch.object(dashboard, "active_processes", return_value=[]):
        with pytest.raises(ValueError, match="epochs"):
            dashboard.start("test", True)
        with pytest.raises(ValueError, match="prepared"):
            dashboard.start("../../outside", 2)


def test_http_rejects_foreign_origins_and_missing_tokens(tmp_path):
    module = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/training_dashboard.py")
    )
    with (
        patch.object(TrainingDashboard, "snapshot", return_value={"runs": [], "configs": []}),
        patch.object(TrainingDashboard, "start", return_value={"id": "test"}) as start,
    ):
        server = module["create_server"](root=tmp_path, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        try:
            connection.request("GET", "/api/status", headers={"Host": "evil.example"})
            response = connection.getresponse()
            assert response.status == 403
            response.read()
            connection.request("GET", "/api/status")
            response = connection.getresponse()
            token = json.loads(response.read())["token"]
            body = json.dumps({"config_id": "test", "epochs": 2})
            connection.request("POST", "/api/start", body=body)
            response = connection.getresponse()
            assert response.status == 403
            response.read()
            start.assert_not_called()
            connection.request(
                "POST",
                "/api/start",
                body=body,
                headers={"X-Dashboard-Token": token, "Origin": "https://evil.example"},
            )
            response = connection.getresponse()
            assert response.status == 403
            response.read()
            start.assert_not_called()
            connection.request(
                "POST", "/api/start", body=body, headers={"X-Dashboard-Token": token}
            )
            response = connection.getresponse()
            assert response.status == 202
            response.read()
            start.assert_called_once_with("test", 2)
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
