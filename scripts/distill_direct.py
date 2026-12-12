from pathlib import Path
import argparse,sys,json,time,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.direct import DirectActorCritic
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=101);p.add_argument('--epochs',type=int,default=120)
a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=False,parents=True);start=time.monotonic();torch.set_num_threads(2);torch.manual_seed(a.seed)
d=np.load(a.data);x=torch.tensor(d['features']);y=torch.tensor(d['actions']);episodes=d['episode'];held=np.unique(episodes)[-2:]
train=np.flatnonzero(~np.isin(episodes,held));valid=np.flatnonzero(np.isin(episodes,held));m=DirectActorCritic(x.shape[1]);opt=torch.optim.Adam(m.actor.parameters(),lr=.001);g=torch.Generator().manual_seed(a.seed)
log=[]
for epoch in range(a.epochs):
 order=torch.tensor(train)[torch.randperm(len(train),generator=g)];losses=[]
 for ix in order.split(256):
  pred=m.command(x[ix]);loss=(pred-y[ix]).square().mean();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
 if epoch%10==0 or epoch==a.epochs-1:
  with torch.no_grad():v=float((m.command(x[valid])-y[valid]).square().mean())
  row={'epoch':epoch,'train_mse':float(np.mean(losses)),'heldout_episode_mse':v};log.append(row);print(json.dumps(row),flush=True)
torch.save({'model':m.state_dict(),'feature_dim':x.shape[1],'seed':a.seed,'source_data':str(Path(a.data).resolve()),'source_data_sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'initialization':'own lawful program distillation, no environment PPO yet'},out/'initial.pt')
(out/'results.json').write_text(json.dumps({'epochs':a.epochs,'samples':len(x),'training_samples':len(train),'heldout_samples':len(valid),'heldout_episodes':held.tolist(),'updates':a.epochs*((len(train)+255)//256),'wall_s':time.monotonic()-start,'metrics':log,'checkpoint_sha256':hashlib.sha256((out/'initial.pt').read_bytes()).hexdigest()},indent=2))
