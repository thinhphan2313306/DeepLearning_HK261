import subprocess, sys
for v in sys.argv[1:]:
    subprocess.run([sys.executable, 'scripts/train_variant.py', '--variant', v], stdout=open(f'train_{v}.log', 'w'), stderr=open(f'train_{v}.err', 'w'))
