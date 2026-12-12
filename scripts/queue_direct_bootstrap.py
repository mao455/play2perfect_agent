#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import time,subprocess,json,os
root=Path(__file__).resolve().parents[1];os.chdir(root);run=root/'runs/041_collect_direct_bootstrap'
while not (run/'process_receipt.json').exists():time.sleep(5)
if (run/'error.txt').exists() or not (run/'results.json').exists():raise RuntimeError('Collection failed; no downstream execution')
d=json.loads((run/'results.json').read_text())
if len(d['episodes'])!=16:raise RuntimeError('Expected all 16 preregistered collection episodes')
py='/home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python'
commands=[
 ('042_distill_direct',[py,'scripts/distill_direct.py','--data',str(run/'own_program_data.npz'),'--out','runs/042_distill_direct','--epochs','160']),
 ('043_initial_direct_dev8',['scripts/run-direct','--out','runs/043_initial_direct_dev8','--mode','eval','--episodes','8','--env-seed','1210000','--checkpoint','runs/042_distill_direct/initial.pt'])]
for name,cmd in commands:
 with (root/'runs'/f'{name}.log').open('x') as file:subprocess.run(cmd,stdout=file,stderr=subprocess.STDOUT,check=True)
