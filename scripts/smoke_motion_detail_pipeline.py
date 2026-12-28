"""Run the real opt-in pipeline adapter on Chelsea; disable unrelated person inference."""
import json
from dataclasses import replace
from pathlib import Path

from football_vision.common.config import load_config
from football_vision.pipeline import run_analysis
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/experiments/motion-detail-pipeline-smoke-v1"


class NoPersonPass:
    name = "person-inference-disabled-for-ball-only-integration-check"

    def detect(self,frame,*,frame_index,timestamp_seconds):
        return []


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    config = load_config(ROOT/"configs/ball-motion-detail-research-v1.json")
    config = replace(config,output_root=str(OUT/"jobs"),
        processing=replace(config.processing,max_frames=700),
        tracking=replace(config.tracking,enabled=False),
        classification=replace(config.classification,enabled=False),
        global_analysis=replace(config.global_analysis,enabled=False),
        field_filter=replace(config.field_filter,enabled=False,near_touchline_ball_gate_enabled=False))
    job = run_analysis(ROOT/"data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4",config,detector=NoPersonPass())
    manifest = json.loads((job/"manifest.json").read_text())
    _write_json_atomic(OUT/"report.json",{"job":str(job),"status":manifest["status"],
        "motion_detail":manifest["summaries"]["motion_detail"],
        "limits":"Ball-only adapter integration check. Pitch gate and person inference intentionally disabled to match the controlled replay."})
    print(job,flush=True)


if __name__ == "__main__":
    main()
