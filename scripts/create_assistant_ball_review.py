"""Fork user controls and apply explicit, visually inspected AI draft anchors."""
import argparse
import copy
import json
from datetime import UTC, datetime
from pathlib import Path

from football_vision.pipeline import sha256_file
from football_vision.tracking.control_review import ActiveBallReviewStore
from football_vision.training.review import _write_json_atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--original-session", type=Path, required=True)
    parser.add_argument("--output-session", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    original = ActiveBallReviewStore(args.job, args.original_session, args.config)
    with original.transaction():
        state = copy.deepcopy(original._state())
        original_hash = sha256_file(original.state_path)
    args.output_session.mkdir(parents=True, exist_ok=False)
    state["assistant_review"] = {
        "parent_controls": str(original.state_path), "parent_sha256": original_hash,
        "decisions_sha256": sha256_file(args.decisions), "created_at": datetime.now(UTC).isoformat(),
        "notice": "Separate AI-drafted visual selections. Existing user selections preserved. Not training ground truth.",
    }
    _write_json_atomic(args.output_session / "active-ball-controls.json", state)
    draft = ActiveBallReviewStore(args.job, args.output_session, args.config)
    for decision in decisions["anchors"]:
        if str(decision["frame"]) in state["events"]:
            raise ValueError("Cannot overwrite an existing user selection")
        payload = draft.save({"type":"event", "action":"select", "author":"assistant",
                              "frame":decision["frame"], "bbox":decision["bbox"],
                              "revision":state["revision"]})
        state = payload["state"]
    payload = draft.session_payload()
    _write_json_atomic(args.output_session / "preview-snapshot.json", payload)
    assert sha256_file(original.state_path) == original_hash, "Original controls changed during this run"
    print("AI draft anchors:", len(decisions["anchors"]))
    print("Frames with a guided ball marker:", sum(bool(f["guided"]) for f in payload["frames"]), "/", payload["count"])
    if args.export:
        print(json.dumps(draft.export(state["revision"])))


if __name__ == "__main__":
    main()
