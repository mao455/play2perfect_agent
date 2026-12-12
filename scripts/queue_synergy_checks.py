#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import subprocess,time,os,json
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);p=Path('runs/054_synergy_pinch_ppo_s103')
while not (p/'process_receipt.json').exists():time.sleep(5)
if (p/'error.txt').exists() or not (p/'after.pt').exists():raise RuntimeError('Synergy training failed; preserve and diagnose')
commands=[
 ('055_synergy_after_cont_dev8',['scripts/run-direct','--out','runs/055_synergy_after_cont_dev8','--mode','eval','--episodes','8','--env-seed','1211000','--checkpoint',str(p/'after.pt'),'--action-space','cartesian_synergy','--handoff','continuous']),
 ('056_recovery_regression',['scripts/run-direct','--out','runs/056_recovery_regression','--mode','eval','--episodes','3','--env-seed','1210002','--checkpoint','runs/048_cartesian_local_ppo_s102/after.pt','--action-space','cartesian','--handoff','fixed'])]
for name,cmd in commands:
 with Path('runs',name+'.log').open('x') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
