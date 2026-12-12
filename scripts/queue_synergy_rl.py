#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import subprocess,time,os
root=Path(__file__).resolve().parents[1];os.chdir(root)
p=Path('runs/053_cartesian_after_fixed_dev8')
while not (p/'process_receipt.json').exists():time.sleep(5)
if (p/'error.txt').exists():raise RuntimeError('Handoff development failure must be diagnosed first')
with Path('runs/054_synergy_pinch_ppo_s103.log').open('x') as f:subprocess.run(['scripts/run-direct','--out','runs/054_synergy_pinch_ppo_s103','--mode','train','--decisions','8192','--env-seed','1203000','--train-seed','103','--checkpoint','runs/050_synergy_dagger_initial/initial.pt','--action-space','cartesian_synergy','--reward','pinch'],stdout=f,stderr=subprocess.STDOUT,check=True)
