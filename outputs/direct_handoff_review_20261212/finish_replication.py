from pathlib import Path
import json,time,hashlib,subprocess,os
ROOT=Path('/home/CNS2025331827/docs/play2perfect_agent');os.chdir(ROOT)
trained=ROOT/'runs/065_independent_synergy_pinch_s104'
while not (trained/'process_receipt.json').exists():time.sleep(5)
if (trained/'error.txt').exists():raise RuntimeError('Independent training failed; diagnose before confirmation')
r=json.loads((trained/'results.json').read_text());assert r['decisions']==8192 and r['optimizer_updates']>0 and r['completed_requested_batch']
# Exact original training source was replayed with only RNG/reset seeds changed.
for p in (ROOT/'runs/054_synergy_pinch_ppo_s103/source/src').rglob('*.py'):
 other=trained/'source/src'/p.relative_to(ROOT/'runs/054_synergy_pinch_ppo_s103/source/src')
 assert p.read_bytes()==other.read_bytes(), 'Independent training source mismatch'
original=ROOT/'runs/060_final_freeze_direct/protocol.json';d=json.loads(original.read_text())
for p,h in d['file_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,'Original runtime freeze changed'
out=ROOT/'runs/066_replication_freeze';out.mkdir(exist_ok=False)
d['created_unix_s']=time.time();d['parent_protocol_sha256']=hashlib.sha256(original.read_bytes()).hexdigest();d['purpose']='Independent RL training-seed confirmation; shared supervised initialization; no privileged audit feedback'
d['env_seed']=1230000;d['instances']=list(range(1230000,1230032));d['episodes']=32
d['conditions']={
 'before_replication':{'checkpoint':'runs/065_independent_synergy_pinch_s104/before.pt','action_space':'cartesian_synergy','handoff':'continuous','run':'runs/067_replication_before_continuous','physical_audit':True},
 'after_replication':{'checkpoint':'runs/065_independent_synergy_pinch_s104/after.pt','action_space':'cartesian_synergy','handoff':'continuous','run':'runs/068_replication_after_continuous','physical_audit':True}}
d['primary_learning_comparison']=['before_replication','after_replication'];d['primary_handoff_comparison']=None
for p in [trained/'before.pt',trained/'after.pt']:d['file_sha256'][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
(out/'protocol.json').write_text(json.dumps(d,indent=2,ensure_ascii=False))
with (out/'queue.log').open('x') as file:subprocess.run(['python','scripts/queue_direct_final.py',str(out/'protocol.json')],stdout=file,stderr=subprocess.STDOUT,check=True)
print('Independent confirmation finished; all physical audit values remain unread.')
