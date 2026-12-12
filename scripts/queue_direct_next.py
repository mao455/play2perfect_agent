#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import subprocess,time,os,json
root=Path(__file__).resolve().parents[1];os.chdir(root);p=Path('runs/048_cartesian_local_ppo_s102')
while not (p/'process_receipt.json').exists():time.sleep(5)
if (p/'error.txt').exists() or not (p/'after.pt').exists():raise RuntimeError('Local PPO failed; dependent evaluation blocked')
items=[
 ('051_synergy_initial_cont_dev8','runs/050_synergy_dagger_initial/initial.pt','cartesian_synergy','continuous',1211000),
 ('052_cartesian_after_cont_dev8','runs/048_cartesian_local_ppo_s102/after.pt','cartesian','continuous',1210000),
 ('053_cartesian_after_fixed_dev8','runs/048_cartesian_local_ppo_s102/after.pt','cartesian','fixed',1210000)]
for name,ck,space,mode,seed in items:
 with Path('runs',name+'.log').open('x') as f:subprocess.run(['scripts/run-direct','--out','runs/'+name,'--mode','eval','--episodes','8','--env-seed',str(seed),'--checkpoint',ck,'--action-space',space,'--handoff',mode],stdout=f,stderr=subprocess.STDOUT,check=True)
