"""Independent tactile actors, symmetric critics, duration-aware PPO and GAE."""
import numpy as np
import torch
from torch import nn
from .tactile import FingerTactileEncoder
from .play_skill import TACTILE_KEYS

class TactileActorCritic(nn.Module):
    def __init__(self,feature_dim,intent_dim=0):
        super().__init__();self.feature_dim=feature_dim;self.intent_dim=intent_dim;self.encoder=FingerTactileEncoder(64);base=feature_dim+64
        self.actor=nn.Sequential(nn.Linear(base,192),nn.Tanh(),nn.Linear(192,192),nn.Tanh(),nn.Linear(192+intent_dim,12))
        self.critic=nn.Sequential(nn.Linear(base,192),nn.Tanh(),nn.Linear(192,128),nn.Tanh(),nn.Linear(128,1))
        self.logstd=nn.Parameter(torch.full((12,),-.9))
        nn.init.normal_(self.actor[-1].weight,std=.005);nn.init.zeros_(self.actor[-1].bias)
        with torch.no_grad():self.actor[-1].bias[2]=.45;self.actor[-1].bias[6]=-.3;self.actor[-1].bias[7:]=-.5
        if intent_dim:
            # Learned inputs to the actor's output layer, not scripted commands.
            nn.init.normal_(self.actor[-1].weight[:,192:],std=.35)
            self.intent_actor=nn.Sequential(nn.Linear(base,64),nn.Tanh(),nn.Linear(64,intent_dim))
            nn.init.zeros_(self.intent_actor[-1].weight);nn.init.zeros_(self.intent_actor[-1].bias)
            self.intent_logstd=nn.Parameter(torch.full((intent_dim,),-.35))
            self.critic_low=nn.Sequential(nn.Linear(base+intent_dim,192),nn.Tanh(),nn.Linear(192,128),nn.Tanh(),nn.Linear(128,1))
            self.initialize_low_critic()
    def initialize_low_critic(self):
        if not self.intent_dim:return
        with torch.no_grad():
            self.critic_low[0].weight.zero_();self.critic_low[0].weight[:,:self.feature_dim+64].copy_(self.critic[0].weight)
            self.critic_low[0].bias.copy_(self.critic[0].bias)
            for i in [2,4]:self.critic_low[i].load_state_dict(self.critic[i].state_dict())
    def encode(self,x,tactile,valid):return torch.cat([x,self.encoder(tactile,valid)],-1)
    def intent_distribution(self,encoded):
        if not self.intent_dim:return None
        return torch.distributions.Normal(self.intent_actor(encoded),self.intent_logstd.clamp(-2.5,0).exp())
    def _context(self,z,intent=None,active=None,draw=None):
        supplied=intent is not None and self.intent_dim>0
        if intent is None:intent=z.new_zeros((len(z),self.intent_dim))
        if active is None:active=torch.full((len(z),),supplied,device=z.device,dtype=torch.bool)
        if draw is None:draw=torch.zeros(len(z),device=z.device,dtype=torch.bool)
        intent=torch.where(active[:,None],intent,torch.zeros_like(intent))
        return intent,active,draw
    def _value(self,z,intent,active,draw):
        high=self.critic(z).squeeze(-1)
        if not self.intent_dim:return high
        low=self.critic_low(torch.cat([z,intent],-1)).squeeze(-1)
        # At an intent draw, baseline must not depend on that sampled action.
        return torch.where(active & ~draw,low,high)
    def from_encoded(self,z,intent=None,active=None,draw=None):
        intent,active,draw=self._context(z,intent,active,draw)
        h=self.actor[3](self.actor[2](self.actor[1](self.actor[0](z))))
        mean=self.actor[4](torch.cat([h,intent],-1))
        scale=torch.where(active[:,None],z.new_tensor(.4),z.new_tensor(1.))
        dist=torch.distributions.Normal(mean,self.logstd.clamp(-2.5,0).exp()*scale)
        return dist,self._value(z,intent,active,draw),self.intent_distribution(z)
    def evaluate_policy(self,x,tactile,valid,intent=None,active=None,draw=None):return self.from_encoded(self.encode(x,tactile,valid),intent,active,draw)
    def forward(self,x,tactile,valid,intent=None,active=None,draw=None):
        dist,value,_=self.evaluate_policy(x,tactile,valid,intent,active,draw);return dist,value
    def value_only(self,x,tactile,valid,intent=None,active=None,draw=None):
        z=self.encode(x,tactile,valid);intent,active,draw=self._context(z,intent,active,draw);return self._value(z,intent,active,draw)


def restore_policy(model,weights,old_feature_dim):
    target=model.state_dict();migrated=[]
    for name,value in weights.items():
        if name not in target:raise ValueError('Unknown policy parameter '+name)
        if target[name].shape==value.shape:target[name]=value
        elif name in ['actor.0.weight','critic.0.weight','critic_low.0.weight'] and old_feature_dim<model.feature_dim:
            dest=target[name];dest.zero_();dest[:,:old_feature_dim]=value[:,:old_feature_dim];dest[:,model.feature_dim:model.feature_dim+64]=value[:,old_feature_dim:old_feature_dim+64]
            if name=='critic_low.0.weight' and value.shape[1]>old_feature_dim+64:dest[:,model.feature_dim+64:]=value[:,old_feature_dim+64:]
            migrated.append(name)
        elif name=='actor.4.weight' and value.shape[1]==192 and target[name].shape[1]==192+model.intent_dim:
            target[name][:,:192]=value;migrated.append(name)
        else:raise ValueError('Unsupported policy tensor migration '+name)
    missing=set(target)-set(weights)
    if any(not k.startswith(('intent_','critic_low.')) for k in missing):raise ValueError('Missing policy parameters '+str(missing))
    model.load_state_dict(target)
    if any(k.startswith('critic_low.') for k in missing):model.initialize_low_critic()
    return dict(migrated_tensors=migrated,new_parameters=sorted(missing),optimizer_compatible=not migrated and not missing)

def tensors(states,device="cpu"):
    x=torch.tensor(np.stack([s[0] for s in states]),dtype=torch.float32,device=device)
    h={k:torch.tensor(np.stack([s[1][k] for s in states]),dtype=torch.float64 if k=='time_s' else torch.float32,device=device) for k in TACTILE_KEYS}
    v=torch.tensor(np.stack([s[1]['valid'] for s in states]),dtype=torch.bool,device=device);return x,h,v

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

def ppo_update(model,opt,rows,rng,epochs=3,minibatch_size=64):
    device=next(model.parameters()).device
    # Rows are grouped into contiguous independent env streams, never interleaved GAE.
    advs={};rets={}
    for env in sorted(set(r['env'] for r in rows)):
        ids=[i for i,r in enumerate(rows) if r['env']==env];r=[rows[i] for i in ids]
        a,b=advantages(*[[x[k] for x in r] for k in ['reward','value','next_value','terminated','boundary','duration']])
        for i,aa,bb in zip(ids,a,b):advs[i]=aa;rets[i]=bb
    adv=torch.tensor([advs[i] for i in range(len(rows))],device=device);ret=torch.tensor([rets[i] for i in range(len(rows))],dtype=torch.float32,device=device)
    raw_adv=adv.clone();adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
    x,h,v=tensors([r['state'] for r in rows],device);actions=torch.tensor(np.stack([r['raw'] for r in rows]),dtype=torch.float32,device=device);oldlp=torch.tensor([r['logp'] for r in rows],device=device)
    contexts=torch.tensor(np.stack([r.get('intent',np.zeros(model.intent_dim)) for r in rows]),dtype=torch.float32,device=device);active=torch.tensor([r.get('intent_active',False) for r in rows],device=device);draw=torch.tensor([r.get('intent_draw',False) for r in rows],device=device)
    if bool((draw & ~active).any()):raise ValueError('Intent draw must be an active, actually sampled decision')
    losses=[];grad_norms=[];count=0
    for epoch in range(epochs):
        order=torch.randperm(len(rows),generator=rng).to(device)
        for idx in order.split(minibatch_size):
            dist,value,high=model.evaluate_policy(x[idx],{k:a[idx] for k,a in h.items()},v[idx],contexts[idx],active[idx],draw[idx]);lp=dist.log_prob(actions[idx]).sum(-1)
            if high is not None:lp=lp+torch.where(draw[idx],high.log_prob(contexts[idx]).sum(-1),torch.zeros_like(lp))
            ratio=(lp-oldlp[idx]).exp()
            loss=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()+.5*(value-ret[idx]).square().mean()-.003*(dist.entropy().sum(-1)+(draw[idx].float()*high.entropy().sum(-1) if high is not None else 0.)).mean()
            opt.zero_grad();loss.backward();grad_norms.append(sum(p.grad.square().sum() for p in model.encoder.parameters() if p.grad is not None).sqrt().detach());nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step();count+=1;losses.append(loss.detach())
    # Direct actor sensitivity to the measured tactile force, distinct from critic gradient.
    energy=h['force_local_N'].square().sum((1,2,3));sample=int(energy.argmax());hh={k:a[sample:sample+1].clone() for k,a in h.items()};hh['force_local_N'].requires_grad_(True)
    xx=x[sample:sample+1].clone().requires_grad_(True);dist,_=model(xx,hh,v[sample:sample+1],contexts[sample:sample+1],active[sample:sample+1],draw[sample:sample+1]);jac,condition_jac=torch.autograd.grad(dist.mean.square().sum(),(hh['force_local_N'],xx))
    return {'learner_device':str(device),'minibatch_size':minibatch_size,'intent_draws':int(draw.sum()),'intent_active_transitions':int(active.sum()),'intent_logprob_accounting':'joint intent/action probability at real draw; conditional action probability otherwise','optimizer_steps':count,'mean_loss':float(torch.stack(losses).mean()),'reward_sum':sum(r['reward'] for r in rows),'reward_terms':{k:sum(r['terms'].get(k,0) for r in rows) for k in rows[0]['terms']},
            'short_condition_input_gradient_norm':float(condition_jac[:,130:].norm()) if x.shape[1]>130 else None,'condition_replay_exact':all(np.array_equal(r['state'][0][130:],r.get('condition',r['state'][0][130:])) for r in rows),
            'raw_advantage_std':float(raw_adv.std(unbiased=False)),'tactile_encoder_grad_norm':float(torch.stack(grad_norms).mean()),'actor_force_input_gradient_norm':float(jac.norm()),'sensitivity_sample_force_energy':float(energy[sample]),'nonzero_force_samples_in_buffer':int((h['force_w_N'].norm(dim=-1)>.1).any(-1).sum()),'valid_physics_samples_in_buffer':int(v.any(-1).sum()),'samples':len(rows)}


def cpu_state(value):
    """Publish detached snapshots; CUDA storage never leaks into live CPU actors."""
    import copy
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_state(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_state(v) for v in value)
    return copy.deepcopy(value)


class AsyncLearner:
    """A single bounded PPO worker, publishing whole versions between control ticks.

    Collected transitions retain their actual behavior probability and version.
    At most one learner job is in flight; unused candidates never enter this queue.
    """
    def __init__(self,models,opts,seed,device="cpu",minibatch_size=64):
        import copy
        from concurrent.futures import ThreadPoolExecutor
        self.device=torch.device(device);self.minibatch_size=minibatch_size
        self.models={k:copy.deepcopy(m).to(self.device) for k,m in models.items()}
        self.opts={k:torch.optim.Adam(m.parameters(),lr=2e-4) for k,m in self.models.items()}
        for k in opts:self.opts[k].load_state_dict(copy.deepcopy(opts[k].state_dict()))
        self.gen=torch.Generator().manual_seed(seed);self.pool=ThreadPoolExecutor(1);self.future=None;self.key=None
    def submit(self,key,rows):
        if self.future is not None:return False
        self.key=key;self.future=self.pool.submit(self._update,key,rows);return True
    def _update(self,key,rows):
        import copy,time
        started=time.monotonic();stat=ppo_update(self.models[key],self.opts[key],rows,self.gen,minibatch_size=self.minibatch_size)
        stat['behavior_versions']=sorted(set(r.get('policy_version',0) for r in rows));stat['learner_wall_s']=time.monotonic()-started
        return key,cpu_state(self.models[key].state_dict()),cpu_state(self.opts[key].state_dict()),stat,self.gen.get_state().clone()
    def poll(self):
        if self.future is None or not self.future.done():return None
        result=self.future.result();self.future=None;self.key=None;return result
    def finish(self):
        if self.future is None:return None
        result=self.future.result();self.future=None;return result
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
