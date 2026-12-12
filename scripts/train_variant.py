"""Train one loss variant (C / G / CG) with settings identical to the baseline except the loss.
Usage: python scripts/train_variant.py --variant CG"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import loss_variants as lv
from ultralytics import YOLO

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=['C', 'G', 'CG'])
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--cache', default='ram')
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--fraction', type=float, default=1.0)
    ap.add_argument('--project', default='runs'); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--data', default='work/RDD2022_YOLO/data.yaml'); ap.add_argument('--name', default=None); ap.add_argument('--model', default='yolo26n.pt')
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    lv.enable_geometry('G' in a.variant)
    YOLO(a.model).train(
        data=str(root / a.data), epochs=a.epochs, imgsz=416, batch=64, device=0,
        workers=a.workers, cache=a.cache, seed=a.seed, patience=0, optimizer='AdamW', lr0=0.001, lrf=0.01,
        weight_decay=0.0005, cos_lr=True, amp=True, plots=True, fraction=a.fraction,
        cls_pw=0.5 if 'C' in a.variant else 0.0,
        project=str(root / a.project), name=a.name or (a.variant if a.seed == 42 else f'{a.variant}_s{a.seed}'), exist_ok=False)
