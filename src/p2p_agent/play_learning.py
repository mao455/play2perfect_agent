"""Independent tactile actors, symmetric critics, duration-aware PPO and GAE."""
import numpy as np
import torch
from torch import nn
from .tactile import FingerTactileEncoder
from .play_skill import TACTILE_KEYS

class TactileActorCritic(nn.Module):
    def __init__(self,feature_dim):
        super().__init__();self.feature_dim=feature_dim;self.encoder=FingerTactileEncoder(64)
        self.actor=nn.Sequential(nn.Linear(feature_dim+64,192),nn.Tanh(),nn.Linear(192,192),nn.Tanh(),nn.Linear(192,12))
        self.critic=nn.Sequential(nn.Linear(feature_dim+64,192),nn.Tanh(),nn.Linear(192,128),nn.Tanh(),nn.Linear(128,1))
        self.logstd=nn.Parameter(torch.full((12,),-.9))
        nn.init.normal_(self.actor[-1].weight,std=.005);nn.init.zeros_(self.actor[-1].bias)
        with torch.no_grad():self.actor[-1].bias[2]=.45;self.actor[-1].bias[6]=-.3;self.actor[-1].bias[7:]=-.5
    def forward(self,x,tactile,valid):
        h=self.encoder(tactile,valid);z=torch.cat([x,h],-1)
        return torch.distributions.Normal(self.actor(z),self.logstd.clamp(-2.5,.0).exp()),self.critic(z).squeeze(-1)

def tensors(states):
    x=torch.tensor(np.stack([s[0] for s in states]),dtype=torch.float32)
    h={k:torch.tensor(np.stack([s[1][k] for s in states]),dtype=torch.float64 if k=='time_s' else torch.float32) for k in TACTILE_KEYS}
    v=torch.tensor(np.stack([s[1]['valid'] for s in states]),dtype=torch.bool);return x,h,v

def snapshot(state):return state.features().copy(),{k:v.copy() for k,v in state.history.items()}

def advantages(rewards,values,next_values,terminated,boundaries,durations,gamma=.99,lam=.95):
    """gamma and lambda defined per 0.1s; timeout bootstraps terminal observation.

    Boundary stops recursive GAE across resets/owner changes, but only actual
    terminal failure disables V(s_next). Durations include short final segments.
    """
    rewards,values,next_values,terminated,boundaries,durations=map(np.asarray,[rewards,values,next_values,terminated,boundaries,durations])
    adv=np.zeros_like(rewards,dtype=np.float32);carry=0.
    for i in range(len(rewards)-1,-1,-1):
        g=gamma**(durations[i]/.1);l=lam**(durations[i]/.1)
        delta=rewards[i]+g*next_values[i]*(1-terminated[i])-values[i]
        carry=delta+g*l*(1-boundaries[i])*carry;adv[i]=carry
    return adv,adv+values

def ppo_update(model,opt,rows,rng,epochs=3):
    # Rows are grouped into contiguous independent env streams, never interleaved GAE.
    advs={};rets={}
    for env in sorted(set(r['env'] for r in rows)):
        ids=[i for i,r in enumerate(rows) if r['env']==env];r=[rows[i] for i in ids]
        a,b=advantages(*[[x[k] for x in r] for k in ['reward','value','next_value','terminated','boundary','duration']])
        for i,aa,bb in zip(ids,a,b):advs[i]=aa;rets[i]=bb
    adv=torch.tensor([advs[i] for i in range(len(rows))]);ret=torch.tensor([rets[i] for i in range(len(rows))],dtype=torch.float32)
    raw_adv=adv.clone();adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
    x,h,v=tensors([r['state'] for r in rows]);actions=torch.tensor(np.stack([r['raw'] for r in rows]),dtype=torch.float32);oldlp=torch.tensor([r['logp'] for r in rows])
    losses=[];grad_norms=[];count=0
    for epoch in range(epochs):
        order=torch.randperm(len(rows),generator=rng)
        for idx in order.split(64):
            dist,value=model(x[idx],{k:a[idx] for k,a in h.items()},v[idx]);lp=dist.log_prob(actions[idx]).sum(-1);ratio=(lp-oldlp[idx]).exp()
            loss=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()+.5*(value-ret[idx]).square().mean()-.003*dist.entropy().sum(-1).mean()
            opt.zero_grad();loss.backward();grad_norms.append(float(sum(p.grad.square().sum() for p in model.encoder.parameters() if p.grad is not None).sqrt()));nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step();count+=1;losses.append(float(loss.detach()))
    # Direct actor sensitivity to the measured tactile force, distinct from critic gradient.
    energy=h['force_local_N'].square().sum((1,2,3));sample=int(energy.argmax());hh={k:a[sample:sample+1].clone() for k,a in h.items()};hh['force_local_N'].requires_grad_(True)
    dist,_=model(x[sample:sample+1],hh,v[sample:sample+1]);jac=torch.autograd.grad(dist.mean.square().sum(),hh['force_local_N'])[0]
    return {'optimizer_steps':count,'mean_loss':float(np.mean(losses)),'reward_sum':sum(r['reward'] for r in rows),'reward_terms':{k:sum(r['terms'].get(k,0) for r in rows) for k in rows[0]['terms']},
            'raw_advantage_std':float(raw_adv.std(unbiased=False)),'tactile_encoder_grad_norm':float(np.mean(grad_norms)),'actor_force_input_gradient_norm':float(jac.norm()),'sensitivity_sample_force_energy':float(energy[sample]),'nonzero_force_samples_in_buffer':int((h['force_w_N'].norm(dim=-1)>.1).any(-1).sum()),'valid_physics_samples_in_buffer':int(v.any(-1).sum()),'samples':len(rows)}
