"""Regression checks for fresh inference and physical-duration migration."""
import copy
import numpy as np
import pytest
from p2p_agent.play_learning import advantages
from p2p_agent.play_monitor import TimingMonitor,DT

def tick(i,episode=0):
    return dict(tick=i,physics_delta=2,control_delta=1,inference_ticks=[i],observation_time_s=[i*DT],result_time_s=[(i+1)*DT],submit_wall_s=i*DT,input_to_submit_s=.003,tick_wall_s=.01,sections_s={},prefix=[False],episodes=[episode],actor_calls=[f'A:{i}:0'])

def test_full_second_has_60_distinct_current_calls():
    t=TimingMonitor(1)
    for i in range(60):t.record(tick(i))
    p=t.summary()['continuous_60_tick_proofs'][0]
    assert (p['physics_steps'],p['decisions'],p['submitted_commands'])==(120,60,60)
    assert len(set(p['call_ids']))==60

def test_held_inference_and_wrong_decimation_are_rejected():
    for field,value in [('inference_ticks',[-1]),('physics_delta',12),('control_delta',6)]:
        r=tick(1);r[field]=value
        with pytest.raises(AssertionError):TimingMonitor(1).record(r)

def test_reset_cannot_be_inside_continuous_proof():
    t=TimingMonitor(1)
    for i in range(90):t.record(tick(i,episode=i//45))
    assert not t.proofs

def test_live_timing_window_is_bounded_but_deadline_counts_are_cumulative():
    t=TimingMonitor(1,summary_window=60)
    for i in range(180):
        r=tick(i);r['submit_wall_s']=i*.015+(.1 if i>=10 else 0.)
        t.record(r)
    s=t.summary()
    assert s['observed_ticks']==180 and s['quantile_window_samples']==60
    assert len(t.intervals)==60 and len(t.total)==60
    assert s['overdue_intervals']==1 and not s['real_time_deadline_met']
    assert s['lifetime_max_s']['submission_interval_s']>.1
    assert s['submission_interval_s']['max']<DT

def test_completed_attempts_are_logged_once_and_counts_survive_live_window():
    from p2p_agent.play_monitor import AttemptMonitor
    m=AttemptMonitor(1)
    for i in range(150):
        m.active[0]=dict(attempt=i,entered=[True]*8,judgable=[True]*8,passed=[True]*7+[False])
        m.finish(0,'reopen',i)
        assert len(m.drain_finished())==1
        assert m.drain_finished()==[]
    s=m.summary(60.,['A'])
    assert s['attempts']==150 and s['completed_attempts']==150
    assert s['stages']['stable_hold']['passed']==150
    assert s['stages']['delivery']['passed']==0
    assert len(s['attempts_detail'])==100

def test_old_time_scale_is_converted_once():
    g=.99**(1/6);l=.95**(1/6)
    a,_=advantages([0]*5+[1],[0]*6,[0]*6,[0]*6,[0]*5+[1],[DT]*6)
    np.testing.assert_allclose(a,[(g*l)**(5-i) for i in range(6)],rtol=1e-6)
    b,_=advantages([0],[0],[1],[0],[1],[DT])
    np.testing.assert_allclose(b,[g],rtol=1e-6)
    assert abs(g**6-.99)<1e-12 and abs((g*l)**6-.99*.95)<1e-12


def test_pending_forecast_never_waits_or_replaces_live_actor():
    from types import SimpleNamespace
    from p2p_agent.play_handoff import PeriodicHandoff
    class Pending:
        def done(self):return False
        def result(self):raise AssertionError('control thread waited for prediction')
    planner=PeriodicHandoff({},SimpleNamespace(ready=False),None)
    planner.future={'jobs':[Pending(),Pending()]}
    live={'A':np.arange(12),'B':np.ones(12)}
    result,trace=planner.plan(SimpleNamespace(current_time=1.,now_hold=False,valid=False,age=12),live)
    np.testing.assert_array_equal(result,live['A']);assert trace['forecast'] is None
    planner.close()

def test_cached_valid_rgb_does_not_calibrate_60hz_dynamics():
    from types import SimpleNamespace
    from p2p_agent.play_skill import blank_history
    from p2p_agent.play_handoff import ObservedDynamics
    s=SimpleNamespace(q=np.zeros(29),qvel=np.zeros(29),center=np.zeros(3),rotation=np.eye(3),history=blank_history(),valid=True,fresh=False,current_time=1.,visual_time=.9,features=lambda:np.zeros(130,dtype=np.float32))
    d=ObservedDynamics(130);d.record(s,np.zeros(12),s)
    assert not d.object_error_window
    assert np.all(d.buffer[-1][2][58:64]==0)


def test_fused_gru_preserves_grucell_equations_and_gradients():
    import torch
    torch.manual_seed(3);cell=torch.nn.GRUCell(32,32);sequence=torch.randn(24,10,32,requires_grad=True);h=torch.zeros(10,32)
    for x in sequence:h=cell(x,h)
    expected=h;old_grad=torch.autograd.grad(h.square().sum(),sequence,retain_graph=True)[0]
    weights=[cell.weight_ih,cell.weight_hh,cell.bias_ih,cell.bias_hh]
    _,new=torch._VF.gru(sequence,torch.zeros(1,10,32),weights,True,1,0.,True,False,False)
    new_grad=torch.autograd.grad(new.square().sum(),sequence)[0]
    torch.testing.assert_close(new[0],expected,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(new_grad,old_grad,rtol=1e-5,atol=1e-6)

def test_short_goals_are_conditions_with_physical_duration_and_same_tick_identity():
    from p2p_agent.play_skill import SkillState,TIPS
    s=SkillState.__new__(SkillState)
    s.current_time=2.;s.short_update_time=None;s.fresh=True;s.holding_goal_active=False;s.drop_reported=False;s.now_hold=False;s.ever_lift=False;s.valid=True;s.distances=np.ones(5)*.02;s.short_goal=None;s.short_condition=np.zeros(6);s.short_goal_id=0;s.rng=np.random.default_rng(42);s.center=np.array([0.,0.,.55]);s.rotation=np.eye(3);s.trace={}
    s.cloud=s.center+np.array([[-.02,-.01,0],[.02,.01,0],[-.02,.01,.01],[.02,-.01,.01]])
    s.fk={}
    for i,k in enumerate(TIPS):
        t=np.eye(4);t[:3,3]=s.center+np.array([-.03 if i==3 else .03,0,0]);s.fk[k]=t
    s.advance_short_goal();g=s.short_goal.copy();condition=s.short_condition.copy()
    assert .4<=g['end']-g['start']<=.6
    s.advance_short_goal();np.testing.assert_array_equal(s.short_condition,condition);assert s.short_goal['id']==g['id']
    s.current_time+=DT;s.advance_short_goal();assert s.short_condition[3]>condition[3];assert s.short_goal['id']==g['id']
    assert not hasattr(s,'last_action') # generating a goal never submits/rewrites an action

def test_changing_visual_target_without_robot_motion_cannot_pay_short_goal():
    from collections import deque
    from p2p_agent.play_skill import SkillState,TIPS,blank_history
    s=SkillState.__new__(SkillState);s.current_time=1.;s.last_reward_time=None;s.z0=.5;s.valid=True;s.fresh=True;s.lift=0.;s.best_lift=0.;s.ever_lift=False;s.now_hold=False;s.best_dist=np.ones(5)*.02;s.distances=s.best_dist.copy();s.q=np.zeros(29);s.previous_q=s.q.copy();s.qvel=np.zeros(29);s.history=blank_history();s.history['valid'][-1]=True;s.window=deque();s.held_last=False;s.events={};s.goal_steps=0;s.trace={};s.short_goal={'aperture':.03,'opposition':.7};s.center=np.array([.01,0,.55]);s.fk={}
    for i,k in enumerate(TIPS):
        t=np.eye(4);t[:3,3]=[.03 if i!=3 else -.03,0,.55];s.fk[k]=t
    s.previous_tips=np.array([s.fk[k][:3,3] for k in TIPS])
    one=s.reward(DT);s.current_time+=DT;s.center+=np.array([.02,0,0]);two=s.reward(DT)
    assert one['short_grip_alignment']==two['short_grip_alignment']==0
    assert one['short_goal_progress']==two['short_goal_progress']==0


def test_local_start_does_not_credit_height_generated_by_open_hand_prefix():
    from p2p_agent.play_skill import SkillState
    s=SkillState.__new__(SkillState);s.valid=True;s.center=np.array([0,0,.57]);s.low=.55;s.size=np.ones(3)*.04;s.distances=np.ones(5)*.03;s.rotation=np.eye(3);s.rng=np.random.default_rng(11);s.goal_id=0
    s.rest_reference=dict(center=np.array([0,0,.5]),low=.48,size=s.size.copy())
    s.begin();assert s.reference_credible;assert abs(s.best_lift-.07)<1e-8;assert not s.ever_lift


def test_unknown_vision_keeps_bootstrap_and_does_not_penalize_a_drop():
    from collections import deque
    from p2p_agent.play_skill import SkillState,blank_history
    s=SkillState.__new__(SkillState);s.current_time=1.;s.last_reward_time=None;s.z0=.5;s.valid=False;s.fresh=False;s.lift=0.;s.now_hold=False;s.qvel=np.zeros(29);s.history=blank_history();s.held_last=True;s.hold_lost_time=.4;s.drop_reported=False;s.events={}
    terms=s.reward(DT);assert terms['drop']==0;assert not s.drop_reported
    adv,_=advantages([0],[0],[2],[0],[1],[DT]);assert abs(float(adv[0])-2*.99**(1/6))<1e-6


def test_one_blue_tool_split_by_occlusion_keeps_both_visible_pieces():
    from p2p_agent.play_vision import object_blob
    rgb=np.full((80,100,3),80,dtype=np.uint8);rgb[30:40,10:30]=[10,30,160];rgb[30:40,65:90]=[10,30,160]
    blob=object_blob(rgb,None)
    assert blob['components']==2
    assert blob['mask'][35,20] and blob['mask'][35,75]
    assert not blob['mask'][35,45] # never fill the occluded region as a measurement


def test_tracking_governor_unwinds_stalled_targets_without_changing_healthy_motion():
    from p2p_agent.cartesian import tracking_limited_velocity
    requested=np.array([.1,-.1,.08]);actual=np.zeros(3);target=np.array([.9,-.9,.013])
    result=tracking_limited_velocity(requested,actual,target)
    assert result[0]<0 and result[1]>0
    assert result[2]==requested[2]
    assert np.max(abs(result))<=.15


def test_first_hold_cannot_pay_delivery_for_a_moving_close_goal():
    from collections import deque
    from p2p_agent.play_skill import SkillState,blank_history
    s=SkillState.__new__(SkillState)
    s.current_time=1.;s.last_reward_time=None;s.z0=.5;s.valid=True;s.fresh=True
    s.lift=.047;s.best_lift=0.;s.ever_lift=False;s.now_hold=True
    s.best_dist=np.ones(5)*.02;s.distances=s.best_dist.copy();s.qvel=np.zeros(29)
    s.history=blank_history();s.previous_tips=None;s.events={};s.goal_steps=0
    s.short_goal={'id':7};s.best_error=.133;s.goal_error=lambda:.0258
    s.orientation_confidence=1.;s.held_last=False
    # Actual new visual interval; no simulated object state or scripted action.
    s.window=deque([(0.8,np.zeros(3),np.zeros(3),np.zeros(3)),
                    (0.9,np.zeros(3),np.zeros(3),np.zeros(3))])
    first=s.reward(DT)
    assert first['hold']>0 and first['goal_progress']==first['goal_bonus']==0
    # The fixed held goal is anchored at assignment; real later improvement pays.
    s.short_goal=None;s.best_error=.05;s.current_time+=DT
    second=s.reward(DT)
    assert abs(second['goal_progress']-20*(.05-.0258))<1e-8


def test_cached_hold_age_cannot_restart_goal_or_resample_intent():
    from p2p_agent.play_skill import SkillState
    from p2p_agent.play_intent import held_context
    s=SkillState.__new__(SkillState)
    s.short_update_time=None;s.current_time=127.4;s.short_goal={'id':6,'end':127.4477}
    s.short_condition=np.ones(6);s.holding_goal_active=False;s.drop_reported=False
    s.ever_lift=False;s.now_hold=True;s.fresh=True;s.trace={};calls=[]
    s.new_goal=lambda:calls.append(s.current_time)
    s.advance_short_goal()
    assert s.holding_goal_active and s.short_goal is None and len(calls)==1
    # Age seven was the actual 101 trigger; no new image or demonstrated drop.
    s.current_time+=7/60;s.fresh=False;s.now_hold=False;s.age=7
    s.advance_short_goal()
    assert s.short_goal is None and len(calls)==1 and held_context(s)
    assert not s.now_hold # retaining intent does not invent holding evidence
    s.drop_reported=True;s.valid=False;s.current_time+=DT
    s.advance_short_goal()
    assert not s.holding_goal_active and not held_context(s)


def test_loaded_trial_motion_uses_synchronized_observed_intervals():
    from p2p_agent.play_skill import blank_history,loaded_relative_motion
    h=blank_history();h['time_s']=np.arange(24)/120;h['valid'][:]=True
    h['force_w_N'][:,0]=[1,0,0];h['force_w_N'][:,3]=[-1,0,0]
    a=(10/120,np.zeros(3),np.zeros(3),np.zeros(3))
    b=(22/120,np.array([0,0,.005]),np.array([0,0,.005]),np.zeros(3))
    assert loaded_relative_motion(h,[a,b])==0 # carried together
    slip=(b[0],b[1],b[2],np.array([.021,0,0]))
    assert abs(loaded_relative_motion(h,[a,slip])-.013)<1e-8
    h['valid'][10]=False
    assert loaded_relative_motion(h,[a,slip])==0 # unknown is not failure
    h['valid'][10]=True;h['force_w_N'][10,3]=0
    assert loaded_relative_motion(h,[a,slip])==0 # no two-endpoint load evidence
    assert loaded_relative_motion(h,[slip])==0
