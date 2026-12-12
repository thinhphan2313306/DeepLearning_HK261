"""Leave-one-country-out split lists (default: Norway). Train/val = other sources' existing train/val splits;
heldout test = ALL images of the held-out source (never seen in training or checkpoint selection)."""
import sys
from pathlib import Path
import yaml
root = Path(__file__).resolve().parents[1]
hold = sys.argv[1] if len(sys.argv) > 1 else 'Norway'
D = root / 'work/RDD2022_YOLO'
out = root / f'work/loco_{hold}'; out.mkdir(parents=True, exist_ok=True)
def imgs(split): return sorted((D / 'images' / split).glob('*.jpg'))
tr = [p for p in imgs('train') if not p.name.startswith(hold + '_')]
va = [p for p in imgs('val') if not p.name.startswith(hold + '_')]
te = [p for s in ('train', 'val', 'test') for p in imgs(s) if p.name.startswith(hold + '_')]
for n, L in (('train', tr), ('val', va), ('heldout', te)):
    (out / f'{n}.txt').write_text('\n'.join(p.resolve().as_posix() for p in L))
    print(n, len(L))
cfg = {'path': out.as_posix(), 'train': 'train.txt', 'val': 'val.txt', 'test': 'heldout.txt', 'nc': 4, 'names': ['D00', 'D10', 'D20', 'D40']}
(out / 'data.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
