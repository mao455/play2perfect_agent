"""Verify actual training commands used learned actor means, preserving noise."""
from pathlib import Path
import sys,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.direct import DirectActorCritic
from p2p_agent.kinematics import Kinematics
from p2p_agent.cartesian import CartesianAdapter
r=Path(sys.argv[1]);assert (r/'process_receipt.json').exists();torch.set_num_threads(2)
before=torch.load(r/'before.pt',map_location='cpu',weights_only=False);dim=len(before['model']['logstd']);m=DirectActorCritic(before['feature_dim'],dim);m.load_state_dict(before['model']);current=DirectActorCritic(before['feature_dim'],dim)
spec=json.loads((r/'public_spec.json').read_text());adapter=CartesianAdapter(Kinematics(spec),spec['joint_limits_rad'],synergy=dim==12) if dim!=29 else None
rows=[json.loads(s) for s in (r/'decisions.jsonl').read_text().splitlines()];actions={};counts={}
for line in (r/'control_journal.jsonl').open():
 d=json.loads(line)
 if d.get('event')=='issued' and d['owner']=='A':
  actions.setdefault(d['decision'],d);counts[d['decision']]=counts.get(d['decision'],0)+1
updates=sorted(int(p.stem.split('_')[1]) for p in r.glob('checkpoint_*.pt') if p.with_suffix('.pt.sha256').exists());active_changed=0;controls_changed=0;mapping_error=0.;max_logp_error=0.;logp_comparisons=0;last_key=None
for d in rows:
 ix=d['decision']
 if ix not in actions:continue
 key=max([0]+[x for x in updates if x<=ix])
 if key!=last_key:
  state=before if key==0 else torch.load(r/f'checkpoint_{key:06d}.pt',map_location='cpu',weights_only=False);current.load_state_dict(state['model']);last_key=key
 x=torch.tensor(d['features'],dtype=torch.float32)[None];raw=np.array(d['raw_action'],dtype=np.float32)
 with torch.no_grad():
  now=current.actor(x)[0].numpy();old=m.actor(x)[0].numpy()
  if 'logp' in d:
   logp_comparisons+=1;max_logp_error=max(max_logp_error,abs(float(current.distribution(x).log_prob(torch.tensor(raw)[None]).sum())-d['logp']))
 original=np.tanh(raw);counter=np.tanh(raw-now+old);q=np.array(actions[ix]['qpos'])
 if adapter is not None:original=adapter.command(original,q);counter=adapter.command(counter,q)
 actual=np.array(actions[ix]['candidate_A']);mapping_error=max(mapping_error,float(np.max(np.abs(actual-original))))
 if np.linalg.norm(counter-original)>1e-6:active_changed+=1;controls_changed+=counts[ix]
result={'actor_controlled_decisions':len(actions),'decisions_with_actual_learned_mean_command_effect':active_changed,'issued_control_commands_with_learned_mean_effect':controls_changed,'max_recomputed_native_action_error':mapping_error,'saved_logp_comparisons':logp_comparisons,'max_saved_logp_error_if_recorded':max_logp_error if logp_comparisons else None,'scope':'Replay each decision with the checkpoint actually current then; keep the same exploration noise and current std, replacing only the actor mean with its initial mean. Counts submitted native commands, not low-level actuator targets after randomized native delay. Not evidence of benefit.'}
(r/'executed_learning_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
