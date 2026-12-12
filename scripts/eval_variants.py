"""Per-class val/test evaluation of loss-variant runs (same protocol as eval_test.py)."""
import json, sys
from pathlib import Path
from ultralytics import YOLO

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    data = str(root / 'work/RDD2022_YOLO/data.yaml')
    res = {}
    for v in sys.argv[1:]:
        m = YOLO(str(root / f'runs/{v}/weights/best.pt'))
        res[v] = {}
        for split in ('val', 'test'):
            r = m.val(data=data, split=split, imgsz=416, batch=32, workers=0, device=0, plots=False,
                      project=str(root / f'runs/{v}'), name=f'eval_{split}', exist_ok=True, verbose=False)
            res[v][split] = dict(P=float(r.box.mp), R=float(r.box.mr), mAP50=float(r.box.map50), mAP50_95=float(r.box.map),
                                 per_class={n: dict(P=float(r.box.p[i]), R=float(r.box.r[i]), AP50=float(r.box.ap50[i]),
                                                    AP50_95=float(r.box.ap[i])) for i, n in enumerate(r.names.values())})
    (root / 'runs/variants_eval.json').write_text(json.dumps(res, indent=2))
