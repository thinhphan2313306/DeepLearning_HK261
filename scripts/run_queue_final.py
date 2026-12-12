import subprocess, sys
py = sys.executable; D = 'work/loco_Japan/data.yaml'
jobs = [
    ('loco_B', [py, 'scripts/train_baseline.py', '--name', 'loco_Japan_B', '--data', D, '--workers', '8', '--cache', 'ram']),
    ('loco_CG', [py, 'scripts/train_variant.py', '--variant', 'CG', '--name', 'loco_Japan_CG', '--data', D]),
    ('yolo26s', [py, 'scripts/train_baseline.py', '--name', 'yolo26s', '--model', 'yolo26s.pt', '--workers', '8', '--cache', 'ram']),
    ('G_s43', [py, 'scripts/train_variant.py', '--variant', 'G', '--seed', '43']),
    ('CG_s43', [py, 'scripts/train_variant.py', '--variant', 'CG', '--seed', '43']),
]
for name, cmd in jobs:
    subprocess.run(cmd, stdout=open(f'train_{name}.log', 'w'), stderr=open(f'train_{name}.err', 'w'))
