from pathlib import Path
import argparse,sys,json,time,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.direct import DirectActorCritic
from p2p_agent.kinematics import Kinematics
from p2p_agent.cartesian import CartesianAdapter
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=102);p.add_argument('--epochs',type=int,default=160)
p.add_argument('--extra-data');p.add_argument('--synergy',action='store_true')
a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=False,parents=True);start=time.monotonic();torch.set_num_threads(2);torch.manual_seed(a.seed)
source=Path(a.data);d=np.load(source/'own_program_data.npz');spec=json.loads((source/'public_spec.json').read_text());kin=Kinematics(spec);limits=np.array(spec['joint_limits_rad']);adapter=CartesianAdapter(kin,limits)
xx=[];yy=[];ww=[];prev=None
for f,act,ep,step in zip(d['features'],d['actions'],d['episode'],d['step']):
 q=limits[:,0]+(f[:29]+1)*.5*(limits[:,1]-limits[:,0]);w=kin.fk(q)['iiwa14_link_7']
 xx.append(np.r_[f,w[:3,:3].ravel()]);yy.append(adapter.label(act,q))
 # All episodes retained. Emphasize starts and changing commands, independent of outcome.
 weight=1.+4.*(step<60)+3.*(prev is not None and np.max(np.abs(act-prev))>.10);ww.append(weight);prev=act.copy()
if a.extra_data:
 extra=np.load(a.extra_data);xx.extend(extra['features']);yy.extend(extra['actions']);ww.extend(extra['weights'])
if a.synergy:yy=[adapter.compress(v) for v in yy]
x=torch.tensor(np.array(xx),dtype=torch.float32);y=torch.tensor(np.array(yy));weights=torch.tensor(ww,dtype=torch.float32);m=DirectActorCritic(x.shape[1],12 if a.synergy else 28);opt=torch.optim.Adam(m.actor.parameters(),lr=.001);g=torch.Generator().manual_seed(a.seed);log=[]
np.savez_compressed(out/'converted_legal_data.npz',features=x.numpy(),actions=y.numpy(),weights=weights.numpy(),episode=np.r_[d['episode'],extra['episode']+int(d['episode'].max())+1] if a.extra_data else d['episode'],step=np.r_[d['step'],extra['step']] if a.extra_data else d['step'])
for epoch in range(a.epochs):
 order=torch.randperm(len(x),generator=g);losses=[]
 for ix in order.split(256):
  per=(m.command(x[ix])-y[ix]).square().mean(-1);loss=(per*weights[ix]).sum()/weights[ix].sum();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
 if epoch%20==0 or epoch==a.epochs-1:
  row={'epoch':epoch,'weighted_training_mse':float(np.mean(losses))};log.append(row);print(json.dumps(row),flush=True)
torch.save({'model':m.state_dict(),'feature_dim':x.shape[1],'action_space':'cartesian_synergy' if a.synergy else 'cartesian','source_data':str(source.resolve()),'initialization':'all 16 own-program episodes, Cartesian velocity distillation; no environment PPO yet'},out/'initial.pt')
(out/'results.json').write_text(json.dumps({'samples':len(x),'epochs':a.epochs,'updates':a.epochs*((len(x)+255)//256),'wall_s':time.monotonic()-start,'metrics':log,'source_data_sha256':hashlib.sha256((source/'own_program_data.npz').read_bytes()).hexdigest(),'checkpoint_sha256':hashlib.sha256((out/'initial.pt').read_bytes()).hexdigest(),'extra_data':a.extra_data,'scope':'Own program initialization, all data including former offline holdout; no heldout accuracy claimed. Future native validation separate.'},indent=2))
