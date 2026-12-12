#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import subprocess,time,json,os
ROOT=Path(__file__).resolve().parents[1];prior=ROOT/'runs/030_grasp_initial_full_dev16';base=ROOT/'runs/028_dexterity_zero_dev16';state=ROOT/'runs/031_queue_state.json'
state.write_text(json.dumps({'pid':os.getpid(),'state':'waiting','waits_for':str(prior/'process_receipt.json')}))
while not (prior/'process_receipt.json').exists():
    if (prior/'error.txt').exists():raise SystemExit('Prior baseline failed; inspect before continuing.')
    time.sleep(3)
if (prior/'error.txt').exists():raise SystemExit('Prior baseline failed; inspect before continuing.')
activity=[json.loads(x) for x in (base/'skill_activity.jsonl').read_text().splitlines()]
active=sum(x['active'] for x in activity)
if active<20:
    state.write_text(json.dumps({'pid':os.getpid(),'state':'needs_skill_boundary_diagnosis','active_decisions':active}))
    raise SystemExit('Too few observed active skill decisions; diagnose program before training.')
cmd=[str(ROOT/'scripts/run-dexterity'),'--out','runs/031_dexterity_ppo_seed91','--source-root',str(base/'source'),'--program','complete_v4','--grasp-checkpoint','runs/014_ppo_recovered_continue/after.pt','--decisions','8192','--train-seed','91','--env-seed','1150000']
state.write_text(json.dumps({'pid':os.getpid(),'state':'launched','command':cmd,'baseline_active_decisions':active}))
with (ROOT/'runs/031_dexterity_learning.log').open('w') as f:done=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
state.write_text(json.dumps({'pid':os.getpid(),'state':'finished','returncode':done.returncode}))
