"""Latency of best.pt checkpoints on an idle GPU: batch 1, 416, fp32, warm-up 30, 3 repeats x 200 test images; also pure forward."""
import json, time, statistics
from pathlib import Path
import torch
from ultralytics import YOLO
if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    imgs = [str(p) for p in sorted((root / 'work/RDD2022_YOLO/images/test').glob('*.jpg'))[:200]]
    out = {}
    for name, run in (('yolo26n', 'baseline'), ('yolo26s', 'yolo26s')):
        m = YOLO(str(root / f'runs/{run}/weights/best.pt'))
        for _ in range(30): m.predict(imgs[0], imgsz=416, verbose=False, device=0)
        e2e = []
        for _ in range(3):
            torch.cuda.synchronize(); t = time.perf_counter()
            for p in imgs: m.predict(p, imgsz=416, verbose=False, device=0)
            torch.cuda.synchronize(); e2e.append((time.perf_counter() - t) / len(imgs) * 1000)
        net = m.model.to('cuda').eval().float(); x = torch.zeros(1, 3, 416, 416, device='cuda')
        with torch.no_grad():
            for _ in range(50): net(x)
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(300): net(x)
            torch.cuda.synchronize(); fwd = (time.perf_counter() - t) / 300 * 1000
        out[name] = dict(params=sum(q.numel() for q in net.parameters()), e2e_ms=e2e, e2e_median_ms=statistics.median(e2e), forward_ms=fwd,
                         peak_mem_MB=torch.cuda.max_memory_allocated() / 1e6, gpu=torch.cuda.get_device_name(0))
    (root / 'runs/latency.json').write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))
