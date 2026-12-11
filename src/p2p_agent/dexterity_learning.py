"""Experimental symmetric PPO for all native joints during carry/insertion.
Inputs and progress proxies are RGB-derived, proprioceptive or static public geometry.
"""
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
from .learning import features as grasp_features

class ActorCritic(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(n,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,29))
        self.critic=nn.Sequential(nn.Linear(n,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
        self.logstd=nn.Parameter(torch.full((29,),-1.5))
        nn.init.zeros_(self.actor[-1].weight);nn.init.zeros_(self.actor[-1].bias)
    def distribution(self,x):return torch.distributions.Normal(self.actor(x),self.logstd.clamp(-3,-.3).exp())
    def value(self,x):return self.critic(x).squeeze(-1)

def features(packet,base,spec,program):
    old=grasp_features(packet,base,spec,program)
    pose=program.rgb_pose;age=program.task_ticks-program.rgb_pose_tick
    valid=pose is not None and age<=36 and program.hole is not None
    geometry=np.zeros(12)
    if valid:
        wrist=program.kin.fk(packet['qpos'][0].astype(float))['iiwa14_link_7']
        goal=program.hole+np.array([0,0,.126 if program.stage=='carry' else .076])
        desired=Rotation.from_euler('y',-np.pi/2).as_matrix()
        geometry=np.r_[(pose[:3,3]-wrist[:3,3])*4,(desired.T@pose[:3,:3])[:,:2].ravel(),(goal-pose[:3,3])*4]
    return np.r_[old,np.clip(geometry,-3,3),[program.stage==s for s in ['carry','insert','retract']],float(valid),min(age/36,2.)].astype(np.float32)

def apply_residual(base,raw,spec):
    return np.clip(base+.6*np.tanh(raw)[None],-1,1).astype(np.float32)

class LegalReward:
    def __init__(self,calibration,kin):self.reset()
    def reset(self):
        self.last_tick=-1000;self.last_potential=None;self.valid=0;self.total=0;self.max_lift=0.
    def observe(self,packet,success=False,program=None):
        self.total+=1
        reward=20.*float(success)
        if program is None or program.rgb_pose is None or program.hole is None:return reward,{'pose_valid':False}
        if program.rgb_pose_tick==self.last_tick:return reward,{'pose_valid':False,'cached_pose':True}
        self.last_tick=program.rgb_pose_tick;self.valid+=1;pose=program.rgb_pose
        goal=np.eye(4);goal[:3,:3]=Rotation.from_euler('y',-np.pi/2).as_matrix()
        goal[:3,3]=program.hole+np.array([0,0,.126 if program.stage=='carry' else .076])
        public_points=np.array([[-.125,0,0],[0,0,0],[.125,0,0],[.115,.065,0],[0,.015,.01]])
        x=public_points@pose[:3,:3].T+pose[:3,3];y=public_points@goal[:3,:3].T+goal[:3,3]
        error=float(np.linalg.norm(x-y,axis=1).mean());potential=float(np.exp(-error/.15))
        if self.last_potential is not None:reward+=5*(potential-self.last_potential)
        self.last_potential=potential
        reward+=.01*potential
        return reward,{'pose_valid':True,'rgb_pose_rmse_px':program.rgb_pose_rmse,'rgb_keypoint_error_proxy_m':error,'potential':potential,'not_native_success_label':True}

def ppo_update(model,optimizer,buffer,last_value,generator):
    states,actions,logps,values,rewards,dones,active=map(np.asarray,zip(*buffer));adv=np.zeros(len(buffer),np.float32);gae=0.
    for i in range(len(buffer)-1,-1,-1):
        nxt=last_value if i==len(buffer)-1 else values[i+1]
        delta=rewards[i]+.99*nxt*(1-dones[i])-values[i]
        gae=delta+.99*.95*(1-dones[i])*gae;adv[i]=gae
    returns=adv+values
    chosen=adv[active>0]
    if len(chosen):adv=(adv-chosen.mean())/(chosen.std()+1e-8)
    x=torch.tensor(states,dtype=torch.float32);a=torch.tensor(actions,dtype=torch.float32)
    lp=torch.tensor(logps,dtype=torch.float32);ad=torch.tensor(adv);ret=torch.tensor(returns,dtype=torch.float32);mask=torch.tensor(active,dtype=torch.float32)
    losses=[];updates=0;actor_updates=0
    for epoch in range(4):
        order=torch.randperm(len(buffer),generator=generator)
        for ids in order.split(128):
            dist=model.distribution(x[ids]);ratio=(dist.log_prob(a[ids]).sum(-1)-lp[ids]).exp();m=mask[ids];den=m.sum().clamp_min(1)
            actor=-(torch.minimum(ratio*ad[ids],ratio.clamp(.8,1.2)*ad[ids])*m).sum()/den
            entropy=(dist.entropy().sum(-1)*m).sum()/den
            value=(model.value(x[ids])-ret[ids]).square().mean();loss=actor+.5*value-.005*entropy
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5)
            if not bool(m.sum()>0):
                for parameter in list(model.actor.parameters())+[model.logstd]:parameter.grad=None
            optimizer.step()
            updates+=1;actor_updates+=int(m.sum()>0);losses.append(float(loss.detach()))
    return {'optimizer_updates':updates,'actor_minibatches_with_active_actions':actor_updates,'active_decisions':int(active.sum()),'mean_loss':float(np.mean(losses)),'mean_reward':float(np.mean(rewards))}
