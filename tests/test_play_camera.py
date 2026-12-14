import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from p2p_agent.camera_rigs import optical_quat,play_workspace_rig,rig_contract
from p2p_agent import play_vision


def test_play_side_view_contains_support_and_lift_volume():
    rig=play_workspace_rig();eye,target=map(np.array,rig['fixed_views'][1])
    q=optical_quat(eye,target,up=(0.,0.,1.))
    rotation=Rotation.from_quat(np.array(q)[[1,2,3,0]]).as_matrix()
    corners=np.array(list(itertools.product(*rig['framing_volume_m'])))
    camera=(corners-eye)@rotation
    pixels=camera[:,:2]/camera[:,2:]*40./33.19737869997174*448+np.array([224,126])
    assert np.all(camera[:,2]>0)
    assert np.all(pixels>12) and np.all(pixels<np.array([448,252])-12)
    assert rig_contract('wrist_bracket_close')['fixed_views'][1]==((-.58,-.06,1.05),(0.,0.,.66))


def test_clipped_fixed_view_cannot_supply_a_complete_pose(monkeypatch):
    images=np.zeros((3,100,100,3),dtype=np.uint8)
    images[0,30:60,0:20,2]=200
    images[1,30:60,30:60,2]=200
    monkeypatch.setattr(play_vision,'projection',lambda c:(np.eye(3,4),None,None))
    def forbidden(*args):
        raise AssertionError('A clipped fixed silhouette entered triangulation')
    monkeypatch.setattr(play_vision,'triangulate',forbidden)
    estimate,blobs=play_vision.estimate_object(images,[None]*3)
    assert estimate is None and blobs[0]['clipped'] and not blobs[1]['clipped']
