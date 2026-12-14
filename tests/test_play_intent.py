import numpy as np
import torch
from types import SimpleNamespace
from p2p_agent.play_learning import TactileActorCritic,tensors,restore_policy
from p2p_agent.play_skill import blank_history
from p2p_agent.play_intent import sample_policy

def fixture():
    h=blank_history();h['valid'][:]=True;h['time_s']=np.arange(24)/120
    state=SimpleNamespace(short_goal={'id':0},policy_intent=None,policy_intent_goal=None,now_hold=False,ever_lift=False,drop_reported=False)
    return state,[(np.zeros(136,np.float32),h)]

def test_intent_is_sampled_once_but_low_actor_still_runs_each_tick():
    torch.manual_seed(7);m=TactileActorCritic(136,intent_dim=4);state,saved=fixture();g=torch.Generator().manual_seed(9)
    a=sample_policy(m,[state],saved,'A',[False],['A'],g,True)
    b=sample_policy(m,[state],saved,'A',[False],['A'],g,True)
    assert a['draw'][0] and not b['draw'][0]
    np.testing.assert_array_equal(a['intent'],b['intent']);assert b['intent_logp'][0]==0
    assert not np.array_equal(a['raw'],b['raw'])
    x,h,v=tensors(saved)
    with torch.no_grad():
        dist,val,high=m.evaluate_policy(x,h,v,torch.tensor(a['intent']),torch.tensor(a['active']),torch.tensor(a['draw']))
        lp=dist.log_prob(torch.tensor(a['raw'])).sum(-1)+high.log_prob(torch.tensor(a['intent'])).sum(-1)
    np.testing.assert_allclose(a['logp'],lp.numpy(),atol=1e-5)
    state.short_goal={'id':1};c=sample_policy(m,[state],saved,'A',[False],['A'],g,True);assert c['draw'][0]

def test_draw_baseline_cannot_depend_on_sampled_intent():
    torch.manual_seed(8);m=TactileActorCritic(136,intent_dim=4);state,saved=fixture();x,h,v=tensors(saved)
    with torch.no_grad():
        m.critic_low[0].weight[:,-4:]=.4
        a=m(x,h,v,torch.zeros(1,4),torch.tensor([True]),torch.tensor([True]))[1]
        b=m(x,h,v,torch.ones(1,4),torch.tensor([True]),torch.tensor([True]))[1]
    torch.testing.assert_close(a,b)

def test_legacy_actor_and_tactile_weights_are_preserved_at_zero_intent():
    torch.manual_seed(10);old=TactileActorCritic(136);new=TactileActorCritic(136,intent_dim=4);result=restore_policy(new,old.state_dict(),136);state,saved=fixture();x,h,v=tensors(saved)
    with torch.no_grad():a,va=old(x,h,v);b,vb=new(x,h,v)
    torch.testing.assert_close(a.mean,b.mean);torch.testing.assert_close(va,vb);assert not result['optimizer_compatible']

def test_unused_B_intent_does_not_mutate_A_memory():
    m=TactileActorCritic(136,intent_dim=4);state,saved=fixture();state.policy_intent=np.ones(4,np.float32);state.policy_intent_goal=3
    result=sample_policy(m,[state],saved,'B',[False],['A'],torch.Generator().manual_seed(5),True)
    assert not result['active'].any() and not result['draw'].any();np.testing.assert_array_equal(state.policy_intent,np.ones(4))
