from pathlib import Path
import sys,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.learning import ActorCritic,features,apply_residual
from p2p_agent.baseline import VisualGrasp

def test_real_packet_whitelist_and_zero_residual():
    p=ROOT/'runs/005_visual_ik_precision'
    spec=json.loads((p/'public_spec.json').read_text());cal=json.loads((p/'camera_initial.json').read_text())
    data=np.load(p/'trajectory.npz');images=np.load(p/'rgb.npz')['rgb']
    packet={'qpos':data['qpos'][65],'qvel':data['qvel'][65],'rgb':images[65]}
    program=VisualGrasp(spec,cal,variant='visual_v2');base=program.act(packet)
    a=features(packet,base,spec,program)
    forbidden=dict(packet,object_pose=np.full(7,np.nan),depth=np.full((10,10),np.inf),seed=999,success=True,contact_force=999)
    b=features(forbidden,base,spec,program)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(apply_residual(base,np.zeros(12),spec),base)
    m=ActorCritic(len(a))
    assert m.actor[0].in_features==m.critic[0].in_features==len(a)
    assert np.isfinite(a).all()
    assert torch.equal(m.actor(torch.tensor(a)[None]),torch.zeros(1,12))
