"""Normal run integrity/skill monitoring; no comparison or statistical study."""
import argparse,json,collections
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run)
counts=collections.Counter();rewards=collections.Counter();roles={k:collections.Counter() for k in ['A','B','executed_A_training_prefix','legal_open_hand_prefix']};first=collections.defaultdict(set);last={};timing_errors=[];sum_error=0.;forces=0.
for line in (root/'control.jsonl').open():
 r=json.loads(line);s=r['observation'];role=r['role'];counts['decisions_recorded']+=1
 roles[role]['decisions']+=1;roles[role]['valid_visual_decisions']+=s['valid'];roles[role]['near_decisions']+=s['valid'] and s['near_min_m']<.05;roles[role]['held_decisions']+=s['now_hold'];roles[role]['contact_decisions']+=s['contact_fingers']>0
 f=np.asarray(r['force_local_N']);forces=max(forces,float(np.linalg.norm(f,axis=-1).max()));valid=np.asarray(r['tactile_valid']).any(-1);ts=np.asarray(r['tactile_sample_times_s']);key=(r['env'],r['episode'])
 observed=ts[valid]
 if len(observed)>1 and np.max(abs(np.diff(observed)-1/120))>1e-6:timing_errors.append([key,r['step'],'sample spacing'])
 if key in last and len(observed) and observed[0]<=last[key]-1e-8:timing_errors.append([key,r['step'],'duplicate sample'])
 if len(observed):last[key]=observed[-1]
 terms=r['reward_terms_discounted'];rewards.update(terms)
 for k,x in terms.items():
  if x>0:first[k].add(key)
 if r.get('reward_terms_each_control'):
  actual={k:sum(x.get(k,0)*.99**(i/6) for i,x in enumerate(r['reward_terms_each_control'])) for k in terms}
  sum_error=max(sum_error,max(abs(actual[k]-terms[k]) for k in terms))
updates=[]
if (root/'updates.jsonl').exists():updates=[json.loads(l) for l in (root/'updates.jsonl').open()]
opt={k:collections.Counter() for k in ['A','B']};sensitivity={k:[] for k in ['A','B']}
for r in updates:
 opt[r['role']].update(r['reward_terms']);sensitivity[r['role']].append({k:r.get(k) for k in ['actor_force_input_gradient_norm','nonzero_force_samples_in_buffer','sensitivity_sample_force_energy','tactile_encoder_grad_norm']})
result={'scope':'single normal training/execution stream; not a comparison','roles':roles,'decision_reward_terms':rewards,'ppo_reward_terms':opt,'first_positive_episodes':{k:len(v) for k,v in first.items()},'max_force_N':forces,'tactile_timing_errors':timing_errors[:10],'tactile_timing_error_count':len(timing_errors),'max_reward_aggregation_error':sum_error,'actor_tactile_sensitivity':sensitivity}
(root/'normal_flow_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
