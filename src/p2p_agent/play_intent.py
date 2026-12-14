"""A sampled policy intent persists; fresh low-level actor feedback runs every tick."""
import time
import numpy as np
import torch
from .play_learning import tensors,snapshot


def held_context(state):return bool((getattr(state,'holding_goal_active',False) or state.now_hold or state.ever_lift) and not state.drop_reported)

def sample_policy(model,states,saved,key,warm,roles,generator,stochastic):
    started=time.monotonic();x,h,v=tensors(saved);prepared=time.monotonic();n=len(states);intent=np.zeros((n,model.intent_dim),np.float32);active=np.zeros(n,bool);draw=np.zeros(n,bool)
    with torch.no_grad():
        encoded=model.encode(x,h,v);high=model.intent_distribution(encoded);encoded_at=time.monotonic()
        for i,s in enumerate(states):
            if key!='A' or warm[i]:continue
            if roles[i]!='A':
                if s.policy_intent is not None and held_context(s):intent[i]=s.policy_intent;active[i]=True
                continue
            if s.short_goal is not None:
                token=s.short_goal['id'];draw[i]=s.policy_intent is None or s.policy_intent_goal!=token;active[i]=True
                if draw[i]:
                    code=high.mean[i]+(high.stddev[i]*torch.randn((model.intent_dim,),generator=generator) if stochastic else 0)
                    s.policy_intent=code.numpy().copy();s.policy_intent_goal=token
            elif not (s.policy_intent is not None and held_context(s)):
                s.policy_intent=None;s.policy_intent_goal=None
            else:active[i]=True
            if active[i]:intent[i]=s.policy_intent
        context_at=time.monotonic();ii=torch.tensor(intent);aa=torch.tensor(active);dd=torch.tensor(draw)
        dist,value,_=model.from_encoded(encoded,ii,aa,dd);raw=dist.mean+(dist.stddev*torch.randn(dist.mean.shape,generator=generator) if stochastic else 0)
        lowlp=dist.log_prob(raw).sum(-1);highlp=torch.where(dd,high.log_prob(ii).sum(-1),torch.zeros_like(lowlp))
    return dict(timing_s=dict(tensors=prepared-started,encode=encoded_at-prepared,context=context_at-encoded_at,actor_and_probability=time.monotonic()-context_at),raw=raw.numpy(),target=raw.tanh().numpy(),logp=(lowlp+highlp).numpy(),value=value.numpy(),intent=intent,active=active,draw=draw,intent_logp=highlp.numpy(),mean=dist.mean.numpy())


def bootstrap_value(model,states,key):
    x,h,v=tensors([snapshot(s) for s in states]);intent=np.zeros((len(states),model.intent_dim),np.float32);active=np.zeros(len(states),bool)
    for i,s in enumerate(states):
        if key=='A' and s.policy_intent is not None and ((s.short_goal is not None and s.short_goal['id']==s.policy_intent_goal) or held_context(s)):
            intent[i]=s.policy_intent;active[i]=True
    with torch.no_grad():return model.value_only(x,h,v,torch.tensor(intent),torch.tensor(active))
