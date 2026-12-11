"""Trusted native simulator boundary; public packet contains only RGB and encoders."""
from pathlib import Path
import numpy as np
import torch
import yaml
from isaaclab.sensors import Camera
from pxr import Usd, UsdPhysics
from isaacsimenvs.tasks.precise_assembly import PreciseAssemblyEnv, PreciseAssemblyEnvCfg
from isaacsimenvs.tasks.play.utils.scene_utils import setup_student_camera, hide_goal_viz_for_student_camera, JOINT_NAMES_CANONICAL
from .camera_rigs import rig_contract
ROOT=Path(__file__).resolve().parents[2]

class RGBAssembly(PreciseAssemblyEnv):
    def __init__(self,cfg):
        self.rig=rig_contract('wrist_bracket_close')
        self.reset_count=0;self.control_count=0;self.physics_count=0;self.last_native=None
        super().__init__(cfg)
        self.calibration=[]
        import omni.replicator.core as rep
        for camera in self.cameras:
            anns=[]
            for path in camera.render_product_paths:
                ann=rep.AnnotatorRegistry.get_annotator('CameraParams');ann.attach(path);anns.append(ann)
            self.calibration.append(anns)
        self.configure_views()
        original_update=self.scene.update
        def count_update(dt):
            if dt>0:self.physics_count+=self.num_envs
            return original_update(dt)
        self.scene.update=count_update

    def _setup_scene(self):
        super()._setup_scene()
        self.cfg.student_obs.enabled=True
        hide_goal_viz_for_student_camera(self);setup_student_camera(self)
        self.cfg.student_obs.enabled=False
        self.cameras=[self.student_camera]
        cfg=self.student_camera.cfg.copy();cfg.prim_path='/World/envs/env_.*/ResearchLocalCamera'
        side=Camera(cfg);self.scene.sensors['research_local_camera']=side;self.cameras.append(side)
        cfg=cfg.copy();mount=self.rig['wrist']
        import omni.usd
        root=omni.usd.get_context().get_stage().GetPrimAtPath('/World/envs/env_0/Robot')
        matches=[p for p in Usd.PrimRange(root) if p.GetName()==mount['parent_body'] and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(matches)!=1:raise RuntimeError('Wrist mount unresolved')
        cfg.prim_path=str(matches[0].GetPath()).replace('/env_0/','/env_.*/')+'/ResearchWristCamera'
        cfg.offset.pos=mount['pos_parent_m'];cfg.offset.rot=mount['quat_parent_ros_wxyz'];cfg.offset.convention='ros'
        cfg.spawn.clipping_range=(.015,3.);cfg.spawn.focal_length=24.
        wrist=Camera(cfg);self.scene.sensors['research_wrist_camera']=wrist;self.cameras.append(wrist)

    def configure_views(self):
        for camera,(eye,target) in zip(self.cameras,self.rig['fixed_views']):
            camera.set_world_poses_from_view(torch.tensor([eye],device=self.device)+self.scene.env_origins,
                torch.tensor([target],device=self.device)+self.scene.env_origins)

    def _reset_idx(self,ids):
        self.reset_count+=self.num_envs if ids is None else len(ids)
        super()._reset_idx(ids)

    def _get_dones(self):
        term,trunc=super()._get_dones()
        self.last_native=(self._termination_reasons['max_successes'].clone(),term.clone(),trunc.clone())
        return term,trunc

    def _get_observations(self):
        # Keep native RNG and buffer side effects; discard privileged tensors.
        super()._get_observations()
        return {}

    def packet(self):
        rgb=[];frames=[]
        for camera in self.cameras:
            camera.update(self.physics_dt,force_recompute=True)
            im=camera.data.output['rgb'][...,:3].clone()
            assert im.dtype==torch.uint8
            rgb.append(im.cpu().numpy());frames.append(camera.frame.cpu().numpy().copy())
        return {'rgb':np.stack(rgb,1),
            'qpos':self.robot.data.joint_pos[:,self._perm_lab_to_canon].cpu().numpy().copy(),
            'qvel':self.robot.data.joint_vel[:,self._perm_lab_to_canon].cpu().numpy().copy(),
            'camera_frame':np.stack(frames,1),'time_s':np.full(self.num_envs,self.control_count/self.num_envs*self.step_dt)}

    def reset_legal(self,seed):
        super().reset(seed=seed);self.configure_views();self.sim.render()
        return self.packet()

    def step_legal(self,action):
        a=np.asarray(action,dtype=np.float32)
        if a.shape!=(self.num_envs,29) or not np.isfinite(a).all():raise ValueError('Invalid native action')
        self.control_count+=self.num_envs
        super().step(torch.as_tensor(np.clip(a,-1,1),device=self.device))
        score,term,trunc=self.last_native
        return self.packet(),score.cpu().numpy(),term.cpu().numpy(),trunc.cpu().numpy()

    def public_spec(self):
        return {'joint_names':JOINT_NAMES_CANONICAL,
            'joint_limits_rad':self.robot.data.soft_joint_pos_limits[0,self._perm_lab_to_canon].cpu().numpy().tolist(),
            'step_dt':self.step_dt,'physics_dt':self.physics_dt,'rig':self.rig,
            'camera_configs':[c.cfg.to_dict() for c in self.cameras],
            'intrinsics':[c.data.intrinsic_matrices.cpu().numpy().tolist() for c in self.cameras],
            'robot_base_pos':self.robot.cfg.init_state.pos,'robot_base_rot':self.robot.cfg.init_state.rot}

    def camera_parameters(self):
        return [[{k:np.asarray(v).tolist() for k,v in a.get_data().items()
            if k in ('cameraViewTransform','cameraProjection','cameraFocalLength','cameraAperture','renderProductResolution')}
            for a in anns] for anns in self.calibration]

def make_env(seed=1100000,num_envs=1,device='cpu'):
    cfg=PreciseAssemblyEnvCfg()
    cfg.from_dict(yaml.safe_load((ROOT/'vendor/play2perfect/isaacsimenvs/cfg/task/PreciseAssembly.yaml').read_text()))
    cfg.seed=seed;cfg.scene.num_envs=num_envs;cfg.scene.env_spacing=8.;cfg.sim.device=device
    s=cfg.student_obs;s.enabled=False;s.image_modality='rgb';s.camera_backend='standard'
    s.image_width=s.image_input_width=448;s.image_height=s.image_input_height=252
    s.focal_length=40.;s.horizontal_aperture_offset=s.vertical_aperture_offset=0.
    cfg.sim.render.rendering_mode='quality';cfg.sim.render.antialiasing_mode='Off'
    return RGBAssembly(cfg)
