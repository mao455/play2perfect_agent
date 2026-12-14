"""Actual PPO/backprop and CPU actor isolation across CUDA publications."""
import copy
import numpy as np
import pytest
import torch
from p2p_agent.play_learning import TactileActorCritic, AsyncLearner, tensors
from p2p_agent.play_skill import blank_history


def leaves(value):
    if torch.is_tensor(value):yield value
    elif isinstance(value,dict):
        for v in value.values():yield from leaves(v)
    elif isinstance(value,(list,tuple)):
        for v in value:yield from leaves(v)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('masked',[False,True])
def test_learner_updates_without_mutating_live_actor_and_can_resume(device,masked):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.manual_seed(31)
    model=TactileActorCritic(136,intent_dim=4);opt=torch.optim.Adam(model.parameters(),lr=2e-4)
    h=blank_history();h['valid'][:]=True;h['time_s']=np.arange(24)/120
    h['force_w_N'][:]=.3;h['force_local_N'][:]=.2
    if masked:h['valid'][:2]=False
    state=(np.linspace(-.2,.2,136,dtype=np.float32),h)
    x,history,valid=tensors([state]*8)
    intent=torch.full((8,4),.1);active=torch.ones(8,dtype=torch.bool);draw=torch.arange(8)%4==0
    with torch.no_grad():
        dist,value,high=model.evaluate_policy(x,history,valid,intent,active,draw)
        raw=dist.sample();logp=dist.log_prob(raw).sum(-1)+torch.where(draw,high.log_prob(intent).sum(-1),0.)
    rows=[dict(env=i%2,state=state,raw=raw[i].numpy(),logp=float(logp[i]),value=float(value[i]),next_value=float(value[i]),reward=.1+i*.01,terminated=0.,boundary=float(i>=6),duration=1/60,terms={'progress':.1},intent=intent[i].numpy(),intent_active=True,intent_draw=bool(draw[i]),condition=state[0][130:].copy()) for i in range(8)]
    before=copy.deepcopy(model.state_dict())
    learner=AsyncLearner({'A':model},{'A':opt},9,device=device,minibatch_size=8)
    try:
        assert learner.submit('A',rows)
        assert not learner.submit('A',rows)
        _,weights,optimizer,stat,_=learner.finish()
        for key,val in model.state_dict().items():torch.testing.assert_close(val,before[key])
        assert any(not torch.equal(weights[k],before[k]) for k in weights)
        assert all(t.device.type=='cpu' for t in leaves((weights,optimizer)))
        assert stat['learner_device']==device and stat['samples']==8 and stat['optimizer_steps']==3
        assert stat['condition_replay_exact'] and stat['intent_draws']==2
        assert stat['actor_force_input_gradient_norm']>0 and stat['tactile_encoder_grad_norm']>0
        model.load_state_dict(weights);opt.load_state_dict(optimizer)
    finally:learner.close()
    resumed=AsyncLearner({'A':model},{'A':opt},10,device=device,minibatch_size=8)
    try:
        assert all(t.device.type==torch.device(device).type for st in resumed.opts['A'].state.values() for k,t in st.items() if k!='step')
        resumed.submit('A',rows);_,weights,optimizer,stat,_=resumed.finish()
        assert all(float(st['step'])==6 for st in optimizer['state'].values())
        assert all(t.device.type=='cpu' for t in leaves((weights,optimizer)))
    finally:resumed.close()
