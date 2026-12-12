#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
"""Fixed before/after development comparison, without checkpoint selection."""
from pathlib import Path
import subprocess,time,json,os,hashlib
ROOT=Path(__file__).resolve().parents[1];train=ROOT/'runs/031_dexterity_ppo_seed91';out=ROOT/'runs/032_dexterity_pair';out.mkdir(exist_ok=False)
freeze={'stage':'development, not final test','program':'complete_v4','n':16,'seeds':list(range(1130000,1130016)),'primary':'native binary full success','checkpoint_rule':'031 before versus final after exactly requested 8192 decisions, no checkpoint selection','fixed_grasp':'014 after','statistics':'paired four cells, exact two-sided McNemar, Clopper-Pearson rates and conservative paired interval','source':str(train/'source')}
(out/'preregistration.json').write_text(json.dumps(freeze,indent=2));state=out/'state.json';state.write_text(json.dumps({'pid':os.getpid(),'state':'waiting','waits_for':str(train/'process_receipt.json')}))
while not (train/'process_receipt.json').exists():
    if (train/'error.txt').exists():raise SystemExit('Training failed; inspect before comparison.')
    time.sleep(3)
result=json.loads((train/'results.json').read_text())
if not result['completed_requested_batch'] or result['cooperatively_stopped']:raise SystemExit('Training did not finish registered batch; do not silently substitute.')
updates=[json.loads(x) for x in (train/'updates.jsonl').read_text().splitlines()]
freeze['actor_active_minibatches']=sum(x['actor_minibatches_with_active_actions'] for x in updates)
freeze['checkpoint_hashes']={name:hashlib.sha256((train/name).read_bytes()).hexdigest() for name in ['before.pt','after.pt']}
freeze['code_hashes']={str(p.relative_to(train/'source')):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['src','scripts'] for p in (train/'source'/folder).rglob('*') if p.is_file()}
(out/'freeze.json').write_text(json.dumps(freeze,indent=2))
for name,checkpoint in [('032_dexterity_initial_dev16','before.pt'),('033_dexterity_learned_dev16','after.pt')]:
    cmd=[str(ROOT/'scripts/run-dexterity'),'--out',f'runs/{name}','--source-root',str(train/'source'),'--program','complete_v4','--grasp-checkpoint','runs/014_ppo_recovered_continue/after.pt','--checkpoint',str(train/checkpoint),'--decisions','4000','--eval-episodes','16','--env-seed','1130000']
    state.write_text(json.dumps({'pid':os.getpid(),'state':'running','run':name,'command':cmd}))
    with (ROOT/f'runs/{name}.log').open('w') as f:done=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if done.returncode:raise SystemExit('Development comparison failed; retain failure and diagnose.')
subprocess.run(['/home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python',str(ROOT/'scripts/paired_statistics.py'),'--initial',str(ROOT/'runs/032_dexterity_initial_dev16/results.json'),'--learned',str(ROOT/'runs/033_dexterity_learned_dev16/results.json'),'--out',str(out),'--expected-n','16','--stage','same complete_v4 dexterity before/after development, not final test'],cwd=ROOT,check=True)
state.write_text(json.dumps({'pid':os.getpid(),'state':'finished'}))
