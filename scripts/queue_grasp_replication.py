#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import subprocess,time,json,os
ROOT=Path(__file__).resolve().parents[1];prior=ROOT/'runs/028_dexterity_zero_dev16';state=ROOT/'runs/029_queue_state.json'
state.write_text(json.dumps({'pid':os.getpid(),'state':'waiting','waits_for':str(prior/'process_receipt.json')}))
while not (prior/'process_receipt.json').exists():
    if (prior/'error.txt').exists():raise SystemExit('Prior dexterity baseline failed; inspect before continuing.')
    time.sleep(3)
if (prior/'error.txt').exists():raise SystemExit('Prior dexterity baseline failed; inspect before continuing.')
for name,checkpoint in [('029_grasp_seed73_full_dev16','runs/021_independent_grasp_seed73/after.pt'),('030_grasp_initial_full_dev16','runs/021_independent_grasp_seed73/before.pt')]:
    cmd=[str(ROOT/'scripts/run-dexterity'),'--out',f'runs/{name}','--source-root',str(prior/'source'),'--program','complete_v4','--grasp-checkpoint',checkpoint,'--zero','--decisions','4000','--eval-episodes','16','--env-seed','1130000']
    state.write_text(json.dumps({'pid':os.getpid(),'state':'launched','run':name,'command':cmd}))
    with (ROOT/f'runs/{name}.log').open('w') as f:done=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if done.returncode:raise SystemExit(f'{name} failed; inspect before continuing.')
state.write_text(json.dumps({'pid':os.getpid(),'state':'finished'}))
