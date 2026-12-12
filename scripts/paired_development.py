#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import subprocess,json,time,os,hashlib
root=Path(__file__).resolve().parents[1]
study=root/'runs/016_paired_development'
study.mkdir(exist_ok=False)
(study/'pid').write_text(str(os.getpid()))
source=root/'runs/014_ppo_recovered_continue/source'
trained=root/'runs/014_ppo_recovered_continue/after.pt'
while not trained.exists():
 if (trained.parent/'error.txt').exists():
  (study/'blocked.json').write_text(json.dumps({'reason':'Training run failed; no final checkpoint'},indent=2));raise SystemExit(2)
 time.sleep(10)
candidates=[('initial',root/'runs/011_ppo_revised_reward/before.pt'),('learned',trained)]
manifest={'seeds':list(range(1130000,1130016)),'source':str(source),'candidates':{n:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in candidates},
 'metric':'native full success, all attempts','stage':'development, not final test'}
(study/'freeze.json').write_text(json.dumps(manifest,indent=2))
results=[]
for name,path in candidates:
 out=root/f'runs/016_{name}_dev16'
 command=[str(root/'scripts/run-learning'),'--out',str(out),'--source-root',str(source),
 '--checkpoint',str(path),'--decisions','4000','--eval-episodes','16','--env-seed','1130000']
 (study/'active.json').write_text(json.dumps({'candidate':name,'command':command},indent=2))
 with (study/f'{name}.log').open('w') as log:
  result=subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
 results.append({'candidate':name,'returncode':result.returncode,'out':str(out)})
 (study/'execution.json').write_text(json.dumps(results,indent=2))
(study/'finished.json').write_text(json.dumps(results,indent=2))
