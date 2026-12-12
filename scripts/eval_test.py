"""Final held-out test evaluation of best.pt (run once, after config is frozen) + latency + example predictions."""
import json, time, sys, platform, random
from pathlib import Path
import torch
from ultralytics import YOLO

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    run = root / 'runs/baseline'
    data = str(root / 'work/RDD2022_YOLO/data.yaml')
    m = YOLO(str(run / 'weights/best.pt'))
    out = {}
    for split in ('val', 'test'):
        r = m.val(data=data, split=split, imgsz=416, batch=32, workers=0, device=0, plots=(split == 'test'),
                  project=str(run), name=f'eval_{split}', exist_ok=True, verbose=True)
        out[split] = dict(P=float(r.box.mp), R=float(r.box.mr), mAP50=float(r.box.map50), mAP50_95=float(r.box.map),
                          per_class={n: dict(P=float(r.box.p[i]), R=float(r.box.r[i]), AP50=float(r.box.ap50[i]),
                                             AP50_95=float(r.box.ap[i])) for i, n in enumerate(r.names.values())})
    # latency: batch 1, 416, GPU fp16-off (default fp32) and amp; warmup then 200 timed
    imgs = sorted((root / 'work/RDD2022_YOLO/images/test').glob('*.jpg'))[:200]
    for _ in range(20): m.predict(str(imgs[0]), imgsz=416, verbose=False, device=0)
    torch.cuda.synchronize(); t = time.perf_counter()
    for p in imgs: m.predict(str(p), imgsz=416, verbose=False, device=0)
    torch.cuda.synchronize(); out['latency_ms_per_image_end2end_bs1'] = (time.perf_counter() - t) / len(imgs) * 1000
    out['params'] = sum(p.numel() for p in m.model.parameters())
    out['env'] = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                      python=sys.version.split()[0], os=platform.platform())
    # example predictions on random test images (seeded)
    random.seed(42); ex = random.sample(sorted((root / 'work/RDD2022_YOLO/images/test').glob('*.jpg')), 24)
    m.predict([str(p) for p in ex], imgsz=416, conf=0.25, save=True, project=str(run), name='test_examples', exist_ok=True, verbose=False)
    (run / 'final_eval.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
