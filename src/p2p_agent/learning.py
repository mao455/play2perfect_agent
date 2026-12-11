"""Symmetric PPO: actor and critic see the same legal RGB/proprio/history features."""
import numpy as np
import torch
from torch import nn
from .vision import red_blob,estimate_bar

class ActorCritic(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(n,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,12))
        self.critic=nn.Sequential(nn.Linear(n,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
        self.logstd=nn.Parameter(torch.full((12,),-.8))
        nn.init.zeros_(self.actor[-1].weight);nn.init.zeros_(self.actor[-1].bias)
    def distribution(self,x):
        return torch.distributions.Normal(self.actor(x),self.logstd.clamp(-3,.5).exp())
    def value(self,x):return self.critic(x).squeeze(-1)

def features(packet,base,spec,program):
    q=packet['qpos'][0];v=packet['qvel'][0];lim=np.asarray(spec['joint_limits_rad'])
    vals=[np.clip(2*(q-lim[:,0])/(lim[:,1]-lim[:,0])-1,-2,2),np.clip(v/5,-2,2),base[0]]
    for im in packet['rgb'][0]:
        b=red_blob(im);h,w=im.shape[:2]
        if b is None:vals.append(np.zeros(7))
        else:
            xy=b['points']/np.array([w,h]);cov=np.cov(xy.T)
            vals.append(np.r_[b['center']/[w,h],b['area']/(w*h),cov[0,0],cov[0,1],cov[1,1],1.])
    vals.append(np.array([program.stage==s for s in ['approach','close','lift','unobserved']],float))
    vals.append(np.array([min(program.t/600,3.)]))
    return np.concatenate(vals).astype(np.float32)

def apply_residual(base,raw,spec):
    a=base.copy();z=np.tanh(raw)
    a[0,:7]+=.6*z[:7]
    fingers=['thumb','index','middle','ring','pinky']
    for i,name in enumerate(spec['joint_names'][7:],start=7):
        for k,f in enumerate(fingers):
            if f in name and any(x in name for x in ['FE','PIP','DIP','IP']):
                a[0,i]+=.35*z[7+k]
    return np.clip(a,-1,1)

class LegalReward:
    def __init__(self,calibration,kin):
        self.calibration=calibration;self.kin=kin;self.reset()
    def reset(self):
        self.reference_z=None;self.t=0;self.max_lift=0.;self.valid=0;self.total=0;self.cached_estimate=None;self.height_history=[]
    def observe(self,packet,success=False):
        self.t+=1;self.total+=1
        if self.t%6==1:self.cached_estimate=estimate_bar(packet['rgb'][0],self.calibration)
        estimate=self.cached_estimate
        center=None if estimate is None else estimate['center']
        if center is None or not np.isfinite(center).all() or not (.35<center[2]<1.1):
            return float(success)*10,{'visible':False,'lift':None}
        self.valid+=1
        if 30<=self.t<=90 and estimate['span']>.20 and estimate['voxels']>=200:
            self.height_history.append(float(estimate['z_low']))
        if len(self.height_history)>=12:self.reference_z=float(np.median(self.height_history))
        if self.reference_z is None:self.reference_z=float(estimate['z_low'])
        f=self.kin.fk(packet['qpos'][0])
        palm=f['iiwa14_link_7'];grip=(palm@np.r_[0.,-.08,.235,1.])[:3]
        distance=float(np.linalg.norm(grip-center))
        lift=max(0.,float(estimate['z_low'])-self.reference_z-.035) if len(self.height_history)>=12 and estimate['span']>.20 and estimate['voxels']>=200 else 0.
        if self.t>30:self.max_lift=max(self.max_lift,lift)
        # Proximity and lift are RGB/FK proxies, never true grasp/insertion labels.
        return .05*np.exp(-distance/.08)+2*min(lift,.20)+10*float(success),{
            'visible':True,'lift':lift,'distance':distance,'rgb_center':center.tolist()}

def ppo_update(model,optimizer,buffer,last_value,generator):
    states,actions,logps,values,rewards,dones=map(np.asarray,zip(*buffer))
    adv=np.zeros(len(buffer),np.float32);gae=0.
    for i in range(len(buffer)-1,-1,-1):
        nxt=last_value if i==len(buffer)-1 else values[i+1]
        delta=rewards[i]+.99*nxt*(1-dones[i])-values[i]
        gae=delta+.99*.95*(1-dones[i])*gae;adv[i]=gae
    returns=adv+values;adv=(adv-adv.mean())/(adv.std()+1e-8)
    x=torch.tensor(states,dtype=torch.float32);a=torch.tensor(actions,dtype=torch.float32)
    lp=torch.tensor(logps,dtype=torch.float32);ad=torch.tensor(adv);ret=torch.tensor(returns,dtype=torch.float32)
    losses=[];updates=0
    for epoch in range(4):
        order=torch.randperm(len(buffer),generator=generator)
        for ids in order.split(128):
            dist=model.distribution(x[ids]);newlp=dist.log_prob(a[ids]).sum(-1)
            ratio=(newlp-lp[ids]).exp()
            actor=-torch.minimum(ratio*ad[ids],ratio.clamp(.8,1.2)*ad[ids]).mean()
            value=(model.value(x[ids])-ret[ids]).square().mean()
            loss=actor+.5*value-.005*dist.entropy().sum(-1).mean()
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            updates+=1;losses.append(float(loss.detach()))
    return {'optimizer_updates':updates,'mean_loss':float(np.mean(losses)),'mean_reward':float(np.mean(rewards))}
