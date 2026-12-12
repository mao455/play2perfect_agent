"""Aggregate the current Play development ledger without study comparisons."""
from pathlib import Path
import json,argparse,collections,hashlib,torch
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
runs=[];totals=collections.Counter();triggered=collections.Counter();optimizer_terms={k:collections.Counter() for k in ['A','B']}
for d in sorted(Path('runs').iterdir()):
 if not d.is_dir() or not d.name[:3].isdigit() or int(d.name[:3])<73:continue
 receipt=d/'receipt.json'
 if not receipt.exists():continue
 r=json.loads(receipt.read_text());r['run']=str(d)
 if (d/'initial.pt').exists() and (d/'latest.pt').exists():
  initial=torch.load(d/'initial.pt',map_location='cpu',weights_only=False);latest=torch.load(d/'latest.pt',map_location='cpu',weights_only=False)
  r['observable_dynamics_optimizer_steps']=max(0,latest.get('dynamics_fit_steps',0)-initial.get('dynamics_fit_steps',0))
 else:r['observable_dynamics_optimizer_steps']=0
 totals['observable_dynamics_optimizer_steps']+=r['observable_dynamics_optimizer_steps'];runs.append(r)
 for k in ['controls','physics_samples','resets','wall_s']:totals[k]+=r.get(k,0)
 for k,v in r.get('optimizer_steps',{}).items():totals['ppo_'+k]+=v
 if (d/'normal_flow_audit.json').exists():
  audit=json.loads((d/'normal_flow_audit.json').read_text());triggered.update(audit['first_positive_episodes'])
  for k in ['A','B']:optimizer_terms[k].update(audit['ppo_reward_terms'][k])
result={'runs':runs,'totals':totals,'optimizer_reward_contributions':optimizer_terms,'positive_reward_episode_counts':triggered,
        'scope':'all current Play probes/failures/prefixes/training/execution since 073; no paired study',
        'cost_limits':'wall sum includes startup and storage; not exclusive GPU hours; simulator initialization before observer and offline analysis unmetered'}
(out/'cost_and_progress.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
hashes={}
for d in runs:
 path=Path(d['run'])
 for name in ['request.json','receipt.json','normal_flow_audit.json','latest.pt','latest.pt.json','source_hashes.json']:
  p=path/name
  if p.exists():hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
(out/'evidence_hashes.json').write_text(json.dumps(hashes,indent=2));print(json.dumps(totals,indent=2))
