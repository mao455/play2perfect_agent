#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import time,subprocess,os,json
root=Path(__file__).resolve().parents[1];os.chdir(root);p=Path('runs/044_direct_ppo_pilot_s101')
while not (p/'process_receipt.json').exists():time.sleep(5)
if (p/'error.txt').exists() or not (p/'after.pt').exists():raise RuntimeError('Pilot failed; do not silently continue')
with Path('runs/045_after_pilot_direct_dev8.log').open('x') as f:subprocess.run(['scripts/run-direct','--out','runs/045_after_pilot_direct_dev8','--mode','eval','--episodes','8','--env-seed','1210000','--checkpoint',str(p/'after.pt')],stdout=f,stderr=subprocess.STDOUT,check=True)
