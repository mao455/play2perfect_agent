from pathlib import Path
import json,csv
root=Path(__file__).resolve().parents[1];rows=[]
for p in sorted((root/'runs').iterdir()):
 if not p.is_dir() or not p.name[:3].isdigit() or int(p.name[:3])<39:continue
 receipt=p/'process_receipt.json';res=p/'results.json';hb=p/'heartbeat.json'
 result=json.loads(res.read_text()) if res.exists() else {}
 costs=json.loads(receipt.read_text()) if receipt.exists() else json.loads(hb.read_text()) if hb.exists() else {}
 if not costs and not result:continue
 es=result.get('episodes',[])
 if isinstance(es,int):es=[]
 if not es and (p/'episodes.json').exists():es=json.loads((p/'episodes.json').read_text())
 rows.append({'run':p.name,'state':'complete' if receipt.exists() or (res.exists() and not (p/'request.json').exists()) else 'running','control_steps':costs.get('control_steps',result.get('control_steps',0)),'resets':costs.get('resets',result.get('resets',0)),'environment_ppo_updates':costs.get('optimizer_updates',0),'distillation_updates':result.get('updates',0) if not receipt.exists() else 0,'wall_s':costs.get('wall_s_through_storage',costs.get('wall_s',result.get('wall_s',0))),'complete_episodes':len(es),'native_success':sum(e['native_success'] for e in es),'stable_proxy_recorded':sum(e.get('stable_proxy_reached',False) for e in es),'stable_proxy_v2_rescore':json.loads((p/'stability_rescore_v2.json').read_text()).get('stable_v2_count') if (p/'stability_rescore_v2.json').exists() else None,'takeover_episodes':sum(e.get('takeovers',0)>0 for e in es),'post_stable_progress_proxy':sum(e.get('post_takeover_stable_progress_proxy',False) for e in es),'partial_steps':result.get('partial_episode_steps',0),'error':(p/'error.txt').exists(),'stopped':(p/'STOP').exists()})
p=root/'runs/039_direct_handoff_protocol';p.mkdir(exist_ok=True)
if rows:
 with (p/'ledger.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(p/'ledger.json').write_text(json.dumps({'rows':rows,'scope':'Only this round. Running costs are heartbeat lower bounds. Wall sums are not exclusive GPU hours; startup implicit physics and developer time not fully metered. All metrics with proxy suffix are legal RGB estimates, not physical ground truth.'},indent=2))
print(json.dumps(rows,indent=2))
