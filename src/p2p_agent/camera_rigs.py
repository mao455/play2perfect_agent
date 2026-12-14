"""Explicit observation-only camera layouts. No object state or task stages."""
import numpy as np
from scipy.spatial.transform import Rotation

RIGS = ('legacy_dual', 'focused_pair', 'wrist_side', 'wrist_opposite', 'wrist_dorsal', 'wrist_lower', 'wrist_overhead', 'wrist_bracket', 'wrist_bracket_close', 'wrist_lower_close', 'third_fixed')
FIXED = (((.32,-.45,1.55),(0.,0.,.68)), ((-.58,-.06,1.05),(0.,0.,.66)))
# Version 4 is deliberately a new calibration identity.  Only the first
# fixed camera moves 10% toward the existing target; focal length and every
# other view stay unchanged so old version-3 recordings are never re-labelled.
FIXED_CLOSE = (((.288,-.405,1.463),(0.,0.,.68)), FIXED[1])
WRISTS = {
    'wrist_side': ((.10,0.,.055),(0.,0.,.25)),
    'wrist_opposite': ((-.10,0.,.055),(0.,0.,.25)),
    'wrist_dorsal': ((0.,.11,.075),(0.,0.,.25)),
    'wrist_lower': ((0.,-.14,.035),(0.,-.09,.25)),
    'wrist_overhead': ((0.,.18,.09),(0.,-.10,.28)),
    'wrist_bracket': ((.12,.16,.07),(0.,-.14,.24)),
}


def optical_quat(eye, target, up=(0.,1.,0.)):
    """ROS optical axes x right, y down, z forward; wxyz in parent frame."""
    z=np.asarray(target)-eye;z=z/np.linalg.norm(z)
    x=np.cross(z,up);x=x/np.linalg.norm(x);y=np.cross(z,x)
    q=Rotation.from_matrix(np.stack((x,y,z),1)).as_quat()
    return tuple(q[[3,0,1,2]])


def rig_contract(name):
    if name not in RIGS: raise ValueError('Unknown camera rig')
    if name=='legacy_dual':return dict(version=2,name=name,ids=['global_oblique','local_opposite'])
    ids=['fixed_high','fixed_side']
    version = 5 if name == 'wrist_lower_close' else 4 if name == 'wrist_bracket_close' else 3
    fixed_views = FIXED_CLOSE if version >= 4 else FIXED
    result=dict(version=version,name=name,ids=ids,fixed_views=fixed_views,fixed_focal_length=40.)
    wrist_name = {'wrist_bracket_close':'wrist_bracket', 'wrist_lower_close':'wrist_lower'}.get(name,name)
    if wrist_name in WRISTS:
        eye,target=WRISTS[wrist_name]
        ids.append('wrist_rgbd')
        result['wrist']=dict(parent_body='iiwa14_link_7',pos_parent_m=eye,
            quat_parent_ros_wxyz=optical_quat(eye,target),convention='ROS optical +Z forward +X right +Y down')
    elif name=='third_fixed':ids.append('fixed_front')
    return result


def play_workspace_rig():
    """Three RGB views with the support/lift volume inside the fixed side view.

    The legacy side framing clips the support plane in executed Play episodes
    (107/6520). This calibration is Play-only; old rig identities stay intact.
    """
    result=rig_contract('wrist_bracket_close')
    result.update(version=6,name='play_workspace_rgb_v1',
        fixed_views=(FIXED_CLOSE[0],((-1.2,-.12,1.4),(0.,0.,.62))),
        framing_volume_m=[[-.25,.25],[-.20,.20],[.50,.80]])
    return result


def renderer_pose_ros(view_transform):
    """Replicator row-vector world->OpenGL view matrix to world ROS pose.

    Read from the same render product as RGB/depth. Unlike CPU USD XformCache,
    the annotator sees physics/Fabric parent motion in this installed Lab fork.
    """
    world_from_gl = np.linalg.inv(np.asarray(view_transform).reshape(4, 4)).T
    rotation = world_from_gl[:3, :3] @ np.diag([1., -1., -1.])
    q = Rotation.from_matrix(rotation).as_quat()
    return np.r_[world_from_gl[:3, 3], q[[3, 0, 1, 2]]].astype(np.float32)
