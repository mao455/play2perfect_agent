from pathlib import Path
from types import SimpleNamespace
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.direct import Tracker,Handoff

def test_real_packet_cache_not_new_evidence_and_input_whitelist():
 p=ROOT/'runs/041_collect_direct_bootstrap';s=json.loads((p/'public_spec.json').read_text());c=json.loads((p/'camera_initial.json').read_text())
 f=next(p.glob('legal_ep0000_step0000.npz'));packet=dict(np.load(f));t=Tracker(s,c);t.update(packet)
 a=t.features(packet);window=len(t.window);t.reward();assert t.reward()==0.
 poisoned=dict(packet,depth=np.full((5,5),np.nan),object_pose=np.nan,seed=999,base_action=np.ones(29),stage='lift')
 np.testing.assert_array_equal(a,t.features(poisoned))
 for _ in range(24):t.update(packet)
 assert len(t.window)==window and not t.stable and not t.trace['fresh_estimate']

def test_handoff_rejects_stationary_agreement_and_recovers_on_loss():
 t=SimpleNamespace(stable=False,tick=101,trace={'lift_proxy_m':0.,'estimate_age_steps':0,'fresh_estimate':True},last_action=np.zeros(29),wrist=np.eye(4),estimate=None)
 b=SimpleNamespace(trace={'ready':True,'target_distance_m':.3},active=False,stage='shadow',hole=None)
 b.release=lambda:setattr(b,'active',False)
 s=Handoff('continuous');z=np.zeros(29)
 assert s.select(z,z,t,b)[1]=='A'
 t.stable=True;t.trace['lift_proxy_m']=.05
 assert s.select(z,z,t,b)[1]=='connector' and s.owner=='B'
 t.stable=False;t.trace['lift_proxy_m']=0.;t.tick+=6;s.select(z,z,t,b)
 t.tick+=6;assert s.select(z,z,t,b)[1]=='A_recovery' and not b.active

def test_cartesian_native_mapping_uses_public_kinematics_only():
 from p2p_agent.cartesian import CartesianAdapter,features
 p=ROOT/'runs/041_collect_direct_bootstrap';s=json.loads((p/'public_spec.json').read_text());c=json.loads((p/'camera_initial.json').read_text())
 packet=dict(np.load(p/'legal_ep0000_step0000.npz'));t=Tracker(s,c);t.update(packet);adapter=CartesianAdapter(t.kin,s['joint_limits_rad'])
 a=adapter.command(np.zeros(28),packet['qpos'][0]);assert a.shape==(29,) and np.isfinite(a).all() and np.max(np.abs(a))<=1
 np.testing.assert_allclose(a[:7],0,atol=1e-6)
 assert len(features(t,packet))==131

def test_synergy_preserves_real_program_hand_targets():
 from p2p_agent.cartesian import CartesianAdapter
 p=ROOT/'runs/041_collect_direct_bootstrap';s=json.loads((p/'public_spec.json').read_text());c=json.loads((p/'camera_initial.json').read_text());t=Tracker(s,c)
 adapter=CartesianAdapter(t.kin,s['joint_limits_rad'],synergy=True);d=np.load(p/'own_program_data.npz')
 for native in d['actions'][::101]:
  z28=np.r_[np.zeros(6),native[7:]];z12=adapter.compress(z28)
  np.testing.assert_allclose(adapter.decode_hand(z12),native[7:],atol=1e-6)

def test_truth_audit_rejected_without_frozen_eval():
 from p2p_agent.frozen_audit import verify
 import pytest
 with pytest.raises(ValueError,match='preregistered'):
  verify(SimpleNamespace(physical_audit=True,freeze=None),ROOT)

def test_unsupported_joint_training_is_rejected():
 from p2p_agent.frozen_audit import verify
 import pytest
 with pytest.raises(ValueError,match='Joint A/B training'):
  verify(SimpleNamespace(physical_audit=False,freeze=None,mode='train',handoff='continuous'),ROOT)
