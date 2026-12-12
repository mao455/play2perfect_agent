#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import subprocess,time,os
root=Path(__file__).resolve().parents[1];os.chdir(root)
while not Path('runs/045_after_pilot_direct_dev8/process_receipt.json').exists():time.sleep(5)
if Path('runs/045_after_pilot_direct_dev8/error.txt').exists():raise RuntimeError('Previous validation failed')
if not Path('runs/046_cartesian_distill_all/initial.pt').exists():raise RuntimeError('Cartesian initialization missing')
cmd=['scripts/run-direct','--out','runs/047_cartesian_initial_continuous_dev8','--mode','eval','--episodes','8','--env-seed','1210000','--checkpoint','runs/046_cartesian_distill_all/initial.pt','--action-space','cartesian','--handoff','continuous']
with Path('runs/047_cartesian_initial_continuous_dev8.log').open('x') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
