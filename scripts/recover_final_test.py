#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import json,subprocess,os
ROOT=Path(__file__).resolve().parents[1];freeze=ROOT/'runs/034_final_freeze';state=freeze/'execution.json'
cmd=[str(ROOT/'eval/run'),'--out','runs/038_final_full_learned_retry_n32','--condition','full_learned','--episodes','32','--env-seed','1160000']
state.write_text(json.dumps({'pid':os.getpid(),'state':'running','condition':'full_learned_retry_same_frozen_policy','command':cmd,'prior_startup_failure':'037'}))
with (ROOT/'runs/038_final_full_learned_retry_n32.log').open('w') as f:done=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
if done.returncode:
 state.write_text(json.dumps({'pid':os.getpid(),'state':'infrastructure_failure','run':'038','returncode':done.returncode}));raise SystemExit('Retry failed; retain it and diagnose.')
py='/home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python'
for name,initial,stage in [('primary','036_final_grasp_only_n32','independent final primary: new dexterity skill; one startup failure disclosed separately'),('secondary','035_final_baseline_n32','independent final secondary descriptive: combined learned pipeline; one startup failure disclosed separately')]:
 subprocess.run([py,str(freeze/'paired_statistics.py'),'--initial',str(ROOT/f'runs/{initial}/results.json'),'--learned',str(ROOT/'runs/038_final_full_learned_retry_n32/results.json'),'--out',str(freeze/name),'--expected-n','32','--stage',stage],cwd=ROOT,check=True)
state.write_text(json.dumps({'pid':os.getpid(),'state':'finished','startup_failures':['037'],'completed_runs':['035','036','038']}))
