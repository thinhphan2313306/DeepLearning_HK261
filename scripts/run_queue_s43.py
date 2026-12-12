import subprocess, sys
jobs = [
    ('baseline_s43', [sys.executable, 'scripts/train_baseline.py', '--name', 'baseline_s43', '--batch', '64', '--workers', '8', '--cache', 'ram', '--seed', '43']),
    ('C_s43', [sys.executable, 'scripts/train_variant.py', '--variant', 'C', '--seed', '43']),
]
for name, cmd in jobs:
    subprocess.run(cmd, stdout=open(f'train_{name}.log', 'w'), stderr=open(f'train_{name}.err', 'w'))
