"""Per-source test-subset AP for existing checkpoints (subsets defined before evaluation = the 7 sources)."""
import json, sys
from pathlib import Path
import yaml
from ultralytics import YOLO

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    D = root / 'work/RDD2022_YOLO'
    srcs = ['China_Drone', 'China_MotorBike', 'Czech', 'India', 'Japan', 'Norway', 'United_States']
    out = root / 'work/per_source'; out.mkdir(exist_ok=True)
    test = sorted((D / 'images/test').glob('*.jpg'))
    for s in srcs:
        L = [p.resolve().as_posix() for p in test if p.name.startswith(s + '_')]
        (out / f'{s}.txt').write_text('\n'.join(L))
        (out / f'{s}.yaml').write_text(yaml.safe_dump({'path': out.as_posix(), 'train': f'{s}.txt', 'val': f'{s}.txt',
                                                        'nc': 4, 'names': ['D00', 'D10', 'D20', 'D40']}, sort_keys=False))
    res = {}
    for v, run in (('B', 'baseline'), ('C', 'C'), ('G', 'G'), ('CG', 'CG')):
        m = YOLO(str(root / f'runs/{run}/weights/best.pt')); res[v] = {}
        for s in srcs:
            r = m.val(data=str(out / f'{s}.yaml'), imgsz=416, batch=32, workers=0, device=0, plots=False, verbose=False,
                      project=str(root / 'runs/per_source_tmp'), name=f'{v}_{s}', exist_ok=True)
            res[v][s] = dict(n=len(list((out / f'{s}.txt').read_text().splitlines())), mAP50_95=float(r.box.map), mAP50=float(r.box.map50),
                             per_class={n: float(r.box.ap[i]) if i in r.box.ap_class_index else None for i, n in enumerate(r.names.values())})
    (root / 'runs/per_source_test.json').write_text(json.dumps(res, indent=2))
