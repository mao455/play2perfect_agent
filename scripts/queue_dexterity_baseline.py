#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
"""Run one authorized development baseline after the existing frozen pair completes."""
from pathlib import Path
import subprocess,time,json,os
ROOT=Path(__file__).resolve().parents[1];pending=ROOT/'runs/023_complete_v3_learned_dev16'
state=ROOT/'runs/028_queue_state.json'
state.write_text(json.dumps({'pid':os.getpid(),'waits_for':str(pending/'process_receipt.json'),'state':'waiting'}))
while not (pending/'process_receipt.json').exists():
    if (pending/'error.txt').exists():raise SystemExit('Prior evaluation failed; inspect it before continuing.')
    time.sleep(3)
if (pending/'error.txt').exists():raise SystemExit('Prior evaluation failed; inspect it before continuing.')
cmd=[str(ROOT/'scripts/run-dexterity'),'--out','runs/028_dexterity_zero_dev16','--program','complete_v4','--grasp-checkpoint','runs/014_ppo_recovered_continue/after.pt','--zero','--decisions','4000','--eval-episodes','16','--env-seed','1130000']
state.write_text(json.dumps({'pid':os.getpid(),'state':'launched','command':cmd}))
with (ROOT/'runs/028_dexterity.log').open('w') as f:
    done=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
state.write_text(json.dumps({'pid':os.getpid(),'state':'finished','returncode':done.returncode}))
