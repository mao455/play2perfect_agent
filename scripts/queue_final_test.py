#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
"""Execute the registered independent test after the development pair ends."""
from pathlib import Path
import json,time,subprocess,os,hashlib
ROOT=Path(__file__).resolve().parents[1];freeze=ROOT/'runs/034_final_freeze';state=freeze/'execution.json';previous=ROOT/'runs/032_dexterity_pair/state.json'
state.write_text(json.dumps({'pid':os.getpid(),'state':'waiting','waits_for':str(previous)}))
while True:
    d=json.loads(previous.read_text())
    if d['state']=='finished':break
    if (ROOT/'runs/033_dexterity_learned_dev16/error.txt').exists():raise SystemExit('Development evaluation failed; inspect before final test.')
    time.sleep(3)
protocol=json.loads((freeze/'protocol.json').read_text())
for number,name in [(35,'baseline'),(36,'grasp_only'),(37,'full_learned')]:
    run=f'runs/{number:03d}_final_{name}_n32';cmd=[str(ROOT/'eval/run'),'--out',run,'--condition',name,'--episodes','32','--env-seed','1160000']
    state.write_text(json.dumps({'pid':os.getpid(),'state':'running','condition':name,'command':cmd}))
    with (ROOT/f'{run}.log').open('w') as f:done=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if done.returncode:raise SystemExit('Final test failed; retain all attempts and inspect recovery.')
py='/home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python'
for name,initial,stage in [('primary','036_final_grasp_only_n32','independent final primary: new dexterity skill'),('secondary','035_final_baseline_n32','independent final secondary descriptive: combined learned pipeline')]:
    subprocess.run([py,str(freeze/'paired_statistics.py'),'--initial',str(ROOT/f'runs/{initial}/results.json'),'--learned',str(ROOT/'runs/037_final_full_learned_n32/results.json'),'--out',str(freeze/name),'--expected-n','32','--stage',stage],cwd=ROOT,check=True)
state.write_text(json.dumps({'pid':os.getpid(),'state':'finished'}))
