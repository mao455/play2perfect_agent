"""Numerical checks of optimized public-encoder geometry, without rollouts."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from p2p_agent.kinematics import Kinematics
from p2p_agent.tactile_fk import EncoderKinematics
ROOT=Path(__file__).resolve().parents[1]

def test_analytic_wrist_jacobian_matches_independent_pose_differences():
    spec=json.loads((ROOT/'runs/109_play_60hz_gpu_parallel/public_spec.json').read_text())
    spec['robot_base_rot']=[.9238795325,0.,0.,.3826834324]
    kin=Kinematics(spec);rng=np.random.default_rng(82)
    for q in rng.uniform(-1,1,(20,29)):
        pose,j=kin.wrist_jacobian(q);np.testing.assert_allclose(pose,kin.fk(q)['iiwa14_link_7'],atol=1e-12)
        expected=np.zeros((6,7));eps=1e-6
        for k in range(7):
            plus=q.copy();minus=q.copy();plus[k]+=eps;minus[k]-=eps
            a=kin.fk(plus)['iiwa14_link_7'];b=kin.fk(minus)['iiwa14_link_7']
            expected[:3,k]=(a[:3,3]-b[:3,3])/(2*eps)
            expected[3:,k]=Rotation.from_matrix(a[:3,:3]@b[:3,:3].T).as_rotvec()/(2*eps)
        np.testing.assert_allclose(j,expected,atol=2e-8,rtol=1e-6)

def test_numpy_sensor_fk_preserves_force_rotation_and_all_finger_positions():
    spec=json.loads((ROOT/'runs/109_play_60hz_gpu_parallel/public_spec.json').read_text())
    fk=EncoderKinematics(ROOT/'vendor/play2perfect/assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf',spec['joint_names'])
    rng=np.random.default_rng(81);q=rng.uniform(-1,1,(8,29)).astype(np.float32);force=rng.normal(size=(8,5,3)).astype(np.float32)
    p,r=fk.numpy(q);oldp,oldr=fk(torch.tensor(q))
    np.testing.assert_allclose(p,oldp.numpy(),atol=5e-7);np.testing.assert_allclose(r,oldr.numpy(),atol=7e-7)
    local=(r.swapaxes(-1,-2)@force[...,None])[...,0]
    expected=(oldr.transpose(-1,-2)@torch.tensor(force)[...,None])[...,0]
    np.testing.assert_allclose(local,expected.numpy(),atol=2e-6)
