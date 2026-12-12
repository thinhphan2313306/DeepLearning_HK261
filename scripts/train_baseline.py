"""Baseline training mirroring notebook cell 11/13 (script entry point for Windows multiprocessing).
Usage: python scripts/train_baseline.py --name baseline [--batch 64] [--workers 8] [--epochs 30] [--fraction 1.0] [--project runs]"""
import argparse
from pathlib import Path
from ultralytics import YOLO

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='baseline'); ap.add_argument('--project', default='runs')
    ap.add_argument('--batch', type=int, default=64); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--fraction', type=float, default=1.0)
    ap.add_argument('--cache', default='False'); ap.add_argument('--imgsz', type=int, default=416); ap.add_argument('--resume', action='store_true'); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--data', default='work/RDD2022_YOLO/data.yaml'); ap.add_argument('--model', default='yolo26n.pt')
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    if a.resume:
        YOLO(str(root / a.project / a.name / 'weights/last.pt')).train(resume=True)
    else:
        YOLO(a.model).train(
            data=str(root / a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            device=0, workers=a.workers, cache=(False if a.cache == 'False' else a.cache), seed=a.seed, patience=0, optimizer='AdamW', lr0=0.001,
            lrf=0.01, weight_decay=0.0005, cos_lr=True, amp=True, plots=True, fraction=a.fraction,
            project=str(root / a.project), name=a.name, exist_ok=False)
