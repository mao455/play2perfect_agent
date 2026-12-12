import copy,unittest
from collections import deque
import numpy as np
import torch
from p2p_agent.tactile import FingerTactileEncoder
from p2p_agent.play_learning import advantages,TactileActorCritic,tensors
from p2p_agent.play_skill import blank_history,SkillState

class Contracts(unittest.TestCase):
 def test_timeout_and_duration(self):
  a,r=advantages([1,1],[0,0],[4,4],[0,1],[1,1],[.1,.05]);self.assertAlmostEqual(float(a[0]),4.96,5);self.assertAlmostEqual(float(a[1]),1.)
 def test_all_samples_and_individual_missing_fingers(self):
  torch.manual_seed(4);h=blank_history();h['time_s']=np.arange(len(h['time_s']))/120;h['valid'][:]=True;h['force_w_N'][7,0]=[2,1,0];h['force_local_N'][7,0]=[2,1,0]
  x,t,v=tensors([(np.zeros(130),h)]);m=TactileActorCritic(130);d,_=m(x,t,v);base=d.mean.detach();t['force_local_N'].requires_grad_(True)
  d,_=m(x,t,v);grad=torch.autograd.grad(d.mean.square().sum(),t['force_local_N'])[0];self.assertGreater(float(grad[0,7,0].norm()),0.)
  v[:,:,0]=False;d0=m(x,t,v)[0].mean.detach();t['force_local_N']=t['force_local_N'].detach().clone();t['force_local_N'][:,:,0]=100;d1=m(x,t,v)[0].mean.detach();torch.testing.assert_close(d0,d1)
 def test_no_reward_on_cached_image_and_no_repeated_lift_bonus(self):
  s=SkillState.__new__(SkillState);s.current_time=1.;s.last_reward_time=None;s.z0=.5;s.valid=True;s.fresh=True;s.lift=.05;s.best_lift=0.;s.ever_lift=False;s.now_hold=False;s.best_dist=np.ones(5)*.02;s.distances=np.ones(5)*.02;s.qvel=np.zeros(29);s.history=blank_history();s.history['valid'][-1]=True;s.history['force_w_N'][-1,[0,3],0]=.2
  s.window=deque([(0,np.array([0,0,.54]),np.array([0,0,.7]),np.zeros(3)),(.1,np.array([0,0,.55]),np.array([0,0,.71]),np.zeros(3))]);s.held_last=False;s.events={};s.goal_steps=0
  one=s.reward(1/60);self.assertGreater(one['early_lift'],0);self.assertEqual(one['first_lift'],3)
  two=s.reward(1/60);self.assertEqual(two['first_lift'],0);self.assertEqual(two['early_lift'],0)
  s.fresh=False;three=s.reward(1/60);self.assertEqual(sum(three.values()),0)
 def test_goal_update_keeps_sensor_history_and_lift_latch(self):
  s=SkillState.__new__(SkillState);s.rng=np.random.default_rng(5);s.center=np.array([0,0,.6]);s.rotation=np.eye(3);s.size=np.ones(3)*.04;s.z0=.5;s.goal_id=0;s.history=blank_history();s.history['force_w_N'][-1,3,0]=1.;s.ever_lift=True
  s.new_goal();self.assertTrue(s.ever_lift);self.assertEqual(s.history['force_w_N'][-1,3,0],1.);self.assertEqual(s.goal_id,1)
 def test_bootstrap_stops_at_owner_boundary_without_discarding_value(self):
  a,r=advantages([0,100],[0,0],[2,0],[0,1],[1,1],[.1,.1]);self.assertAlmostEqual(float(a[0]),1.98,5)
 def test_zero_force_normalization_has_actor_gradient(self):
  torch.manual_seed(6);h=blank_history();h['time_s']=np.arange(24)/120;h['valid'][:]=True;x,t,v=tensors([(np.zeros(130),h)]);t['force_local_N'].requires_grad_(True);m=TactileActorCritic(130)
  d,_=m(x,t,v);g=torch.autograd.grad(d.mean.square().sum(),t['force_local_N'])[0];self.assertGreater(float(g.norm()),0.)
if __name__=='__main__':unittest.main()
