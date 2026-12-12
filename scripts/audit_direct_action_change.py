from pathlib import Path
import argparse,sys,json,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.direct import DirectActorCritic
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();r=Path(a.run);torch.set_num_threads(2)
b=torch.load(r/'before.pt',map_location='cpu',weights_only=False);z=torch.load(r/'after.pt',map_location='cpu',weights_only=False);dim=len(b['model']['logstd']);m=DirectActorCritic(b['feature_dim'],dim);n=DirectActorCritic(z['feature_dim'],dim);m.load_state_dict(b['model']);n.load_state_dict(z['model'])
rows=[json.loads(x) for x in (r/'decisions.jsonl').read_text().splitlines()];f=torch.tensor([x['features'] for x in rows],dtype=torch.float32)
with torch.no_grad():before=m.command(f).numpy();after=n.command(f).numpy()
if dim==28:
 from p2p_agent.kinematics import Kinematics
 from p2p_agent.cartesian import CartesianAdapter
 spec=json.loads((r/'public_spec.json').read_text());lim=np.array(spec['joint_limits_rad']);adapter=CartesianAdapter(Kinematics(spec),lim)
 qs=lim[:,0]+(f.numpy()[:,:29]+1)*.5*(lim[:,1]-lim[:,0]);before=np.array([adapter.command(v,q) for v,q in zip(before,qs)]);after=np.array([adapter.command(v,q) for v,q in zip(after,qs)])
delta=np.linalg.norm(after-before,axis=1);param=sum(float((z['model'][k]-v).square().sum()) for k,v in b['model'].items() if k.startswith('actor.'))**.5
result={'inputs':len(rows),'changed_native_commands':int((delta>1e-7).sum()),'mean_native_command_l2':float(delta.mean()),'max_native_command_l2':float(delta.max()),'actor_parameter_l2_change':param,'before_sha256':hashlib.sha256((r/'before.pt').read_bytes()).hexdigest(),'after_sha256':hashlib.sha256((r/'after.pt').read_bytes()).hexdigest(),'scope':'Offline fixed-legal-input command counterfactual only; not paired environment utility or actual motor target effect after native random delay.'}
(r/'action_change_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
