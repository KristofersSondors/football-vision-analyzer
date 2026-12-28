"""Extract native-pixel event crops for manual visual drafting, without labels."""
import json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/contact-discovery-20260926'
EVENTS = [
    ('amateur', 3060, [720, 420, 400, 280]),
    ('amateur', 3360, [650, 340, 500, 300]),
    ('amateur', 3240, [850, 450, 500, 400]),
    ('france', 1200, [400, 400, 700, 300]),
    ('france', 960, [100, 230, 350, 250]),
]

def main():
    inventory = json.loads((OUT / 'inventory.json').read_text())
    records = []
    for source, center, crop in EVENTS:
        cap = cv2.VideoCapture(inventory[source]['source'])
        fps = cap.get(cv2.CAP_PROP_FPS)
        for offset in (-0.5, 0, 0.5):
            frame = round((center + offset) * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, im = cap.read()
            assert ok
            stem = f'{source}-{center}-{offset:+.1f}'
            assert cv2.imwrite(str(OUT / f'{stem}-native.png'), im)
            x, y, w, h = crop
            patch = im[y:y+h, x:x+w]
            assert cv2.imwrite(str(OUT / f'{stem}-crop.png'), patch)
            records.append(dict(stem=stem, source=source, event_id=f'{source}-{center}',
                                frame=frame, time=frame/fps, crop=crop))
        cap.release()
    (OUT / 'events.json').write_text(json.dumps(records, indent=2))

if __name__ == '__main__':
    main()
