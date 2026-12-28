from pathlib import Path
import hashlib, json

d = Path("outputs/research/holdout-v42")
for name in ["setup_v30", "adapt_v30", "broadcast_v31", "test_holdout_v37"]:
    p = Path("scripts") / (name + ".py")
    s = (
        p.read_text()
        .replace("holdout-v30", "holdout-v42")
        .replace("broadcast-v31", "broadcast-v42")
        .replace("v_ITo3sCnpw_k_c0", "v_dw7LOz17Omg_c")
        .replace("v_I*", "v_dw*")
        .replace("holdout-v37", "holdout-v42")
        .replace("broadcast-v37", "broadcast-v42")
        .replace("pan-v37", "pan-v42")
    )
    q = d / p.name
    if q.exists():
        assert q.read_text() == s
    else:
        q.write_text(s)
files = [
    *Path("src/football_vision").rglob("*.py"),
    *Path("scripts").glob("*.py"),
    *d.glob("*.py"),
    d.parent / "reid-v38/results/projection.npy",
    d.parent / "reid-v38/results/training.json",
]
protocol = dict(
    clips=["v_dw7LOz17Omg_c053", "v_dw7LOz17Omg_c067"],
    policy="Frozen v40 guarded vs v41 run on both complete clips, v41 tile secondary. No tuning. Report switches, conflicts, assignments, precision, recall and IDF1.",
    files={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
)
p = d / "protocol.json"
if p.exists():
    assert protocol == json.loads(p.read_text())
else:
    p.write_text(json.dumps(protocol, indent=2))
