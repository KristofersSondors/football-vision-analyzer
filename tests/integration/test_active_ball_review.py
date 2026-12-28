import importlib.util
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from football_vision.common.config import BallTrackingConfig, PipelineConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.ingestion import iter_video_frames
from football_vision.pipeline import run_analysis, sha256_file
from football_vision.tracking.control_review import ActiveBallReviewStore, StaleRevision


@pytest.fixture
def review_store(sample_video, tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    config = PipelineConfig(ball_tracking=BallTrackingConfig(enabled=True))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()))
    manifest = {"status":"succeeded","source_video":str(sample_video),
                "source_sha256":sha256_file(sample_video),"configuration":config.to_dict(),
                "counters":{"processed_frames":12}}
    (job / "manifest.json").write_text(json.dumps(manifest))
    records = [Detection(f"b{i}",i,i/10,"ball",.9,BoundingBox(50,40,54,44),track_id=1000000)
               for i in (0,1,2,7,8,9,10,11)]
    (job / "detections.jsonl").write_text("".join(json.dumps(x.to_dict())+"\n" for x in records))
    return ActiveBallReviewStore(job, tmp_path / "controls", config_path), config_path


def test_review_queue_and_controls_are_separate_and_revisioned(review_store):
    store, config = review_store
    before = sha256_file(store.records_path)
    session = store.session_payload()
    assert session["queue"][0]["start"] == 3
    assert session["queue"][0]["end"] == 6
    assert all(not frame["guided"] for frame in session["frames"])
    updated = store.save({"type":"event","frame":0,"action":"select","bbox":[50,40,4,4],"revision":0})
    assert updated["frames"][0]["guided"][0]["detection_id"].startswith("manual-active-")
    assert updated["frames"][1]["status"] == "tracked"
    assert updated["state"]["reviews"] == {}
    second = ActiveBallReviewStore(store.job, store.directory, config)
    with pytest.raises(StaleRevision):
        second.save({"type":"event","frame":2,"action":"lost","revision":0})
    assert second.session_payload()["state"]["revision"] == 1
    second.save({"type":"review","id":"3:6","decision":"needs_label","revision":1})
    assert store.session_payload()["state"]["reviews"] == {"3:6":"needs_label"}
    assert sha256_file(store.records_path) == before
    with pytest.raises(ValueError):
        store.save({"type":"event","frame":999,"action":"lost","revision":2})
    assert store.session_payload()["state"]["revision"] == 2


def test_export_is_explicitly_guided_and_original_unchanged(review_store):
    store, _ = review_store
    with pytest.raises(ValueError,match="Select"):
        store.export(0)
    before = sha256_file(store.records_path)
    store.save({"type":"event","frame":0,"action":"select","bbox":[50,40,4,4],"revision":0})
    output = Path(store.export(1)["output"])
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["kind"] == "guided-ball-replay"
    assert manifest["status"] == "succeeded"
    assert manifest["counters"]["manual_ball_selections"] == 1
    assert len(list(iter_video_frames(output / "annotated.mp4"))) == 12
    assert sha256_file(store.records_path) == before


def test_assistant_drafts_have_a_review_queue_and_preserved_provenance(review_store):
    store, _ = review_store
    session = store.save({"type":"event", "frame":0, "action":"select", "bbox":[50,40,4,4],
                          "author":"assistant", "revision":0})
    assert session["state"]["events"]["0"]["author"] == "assistant"
    assert session["queue"][0]["id"] == "assistant:0"
    assert session["frames"][0]["guided"][0]["detection_id"].startswith("assistant-active-")
    reviewed = store.save({"type":"review", "id":"assistant:0", "decision":"okay", "revision":1})
    assert reviewed["state"]["reviews"]["assistant:0"] == "okay"
    output = Path(store.export(2)["output"])
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["counters"]["assistant_ball_selections"] == 1
    assert manifest["counters"]["manual_ball_selections"] == 0


def test_full_pipeline_accepts_controls_without_automatic_start(review_store,tmp_path):
    store, _ = review_store
    store.save({"type":"event","frame":2,"action":"select","bbox":[50,40,4,4],"revision":0})
    class Detector:
        name = "test-ball"
        def detect(self, frame, *, frame_index, timestamp_seconds):
            return [Detection(f"b{frame_index}",frame_index,timestamp_seconds,"ball",.9,
                              BoundingBox(50,40,54,44))]
    from dataclasses import replace
    config = replace(store.config,output_root=str(tmp_path / "fresh"))
    output = run_analysis(store.source,config,detector=Detector(),ball_controls_path=store.state_path)
    records = [json.loads(line) for line in (output / "detections.jsonl").read_text().splitlines()]
    assert not [r for r in records if r["label"]=="ball" and r["frame_index"]<2]
    assert any(r["detection_id"].startswith("manual-active-") for r in records)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["configuration"]["ball_controls"]["sha256"] == sha256_file(store.state_path)


def test_http_guards_reject_cross_origin_and_stale_writes(review_store):
    store, _ = review_store
    script = Path(__file__).resolve().parents[2] / "scripts/review_active_ball.py"
    spec = importlib.util.spec_from_file_location("active_server",script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    static = script.parents[1] / "frontend/active-ball"
    server = ThreadingHTTPServer(("127.0.0.1",0),module.handler_factory(store,static,"token"))
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    def request(method,path,payload=None,headers=None):
        connection = HTTPConnection("127.0.0.1",server.server_port)
        connection.request(method,path,json.dumps(payload) if payload is not None else None,headers or {})
        response = connection.getresponse(); body=response.read(); status=response.status
        connection.close();return status,body
    try:
        assert request("GET","/")[0]==200
        assert request("GET","/api/session",headers={"Host":"evil.example"})[0]==403
        assert request("GET","/api/frames/-1")[0]==400
        assert request("GET","/api/frames/0")[1].startswith(b"\xff\xd8")
        payload={"type":"event","frame":0,"action":"lost","revision":0}
        assert request("POST","/api/control",payload)[0]==403
        assert request("POST","/api/control",payload,{"X-Review-Token":"token","Origin":"https://evil.example"})[0]==403
        assert request("POST","/api/control",payload,{"X-Review-Token":"token"})[0]==200
        assert request("POST","/api/control",payload,{"X-Review-Token":"token"})[0]==409
    finally:
        server.shutdown();server.server_close();thread.join()
