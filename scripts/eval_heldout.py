"""Evaluate leave-one-country-out checkpoints on the held-out country (all its images, never seen)."""
import json, sys
from pathlib import Path
from ultralytics import YOLO
if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]; hold = sys.argv[1]; res = {}
    for name in sys.argv[2:]:
        m = YOLO(str(root / f'runs/{name}/weights/best.pt')); res[name] = {}
        for split in ('val', 'test'):
            r = m.val(data=str(root / f'work/loco_{hold}/data.yaml'), split=split, imgsz=416, batch=32, workers=0, device=0,
                      plots=False, verbose=False, project=str(root / 'runs/heldout_tmp'), name=f'{name}_{split}', exist_ok=True)
            res[name]['seen_val' if split == 'val' else f'heldout_{hold}'] = dict(P=float(r.box.mp), R=float(r.box.mr), mAP50=float(r.box.map50), mAP50_95=float(r.box.map),
                per_class={n: dict(AP50_95=float(r.box.ap[i]), R=float(r.box.r[i])) for i, n in enumerate(r.names.values())})
    (root / f'runs/heldout_{hold}.json').write_text(json.dumps(res, indent=2))
    for n, d in res.items():
        for k, x in d.items(): print(n, k, f"AP50-95 {x['mAP50_95']:.4f} AP50 {x['mAP50']:.4f} R {x['R']:.3f}", {c: round(v['AP50_95'], 3) for c, v in x['per_class'].items()})
