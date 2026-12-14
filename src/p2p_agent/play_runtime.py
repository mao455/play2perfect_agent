"""Play scene with RGB/encoder/five normal-force boundary, no state rewards.

The original downstream RGBAssembly is deliberately left intact. Play's scene,
reset distribution and actuator pipeline are reused; skill goals/rewards/dones
are computed outside the simulator exclusively from the public sensor packet.
"""
from pathlib import Path
import time
import numpy as np
import torch
import yaml
from pxr import Usd, UsdPhysics, PhysxSchema, UsdShade, Sdf, Gf
from isaaclab.sensors import Camera, ContactSensor, ContactSensorCfg
import isaaclab.sim as sim_utils
from isaacsimenvs.tasks.play import PlayEnv, PlayEnvCfg
from isaacsimenvs.tasks.play.utils.scene_utils import setup_student_camera, hide_goal_viz_for_student_camera, JOINT_NAMES_CANONICAL
from isaacsimenvs.tasks.play.utils.action_utils import apply_action_pipeline
from .camera_rigs import play_workspace_rig
from .tactile_fk import EncoderKinematics, rotate_force_to_link, FINGERS

ROOT=Path(__file__).resolve().parents[2]
DISTAL_BODIES=FINGERS

class RGBTactilePlay(PlayEnv):
    def __init__(self,cfg):
        self.rig=play_workspace_rig()
        self.control_count=0;self.physics_count=0;self.reset_count=0;self.sample_tick=0
        self._samples=[];self._sampling=False
        super().__init__(cfg)
        self._fk=EncoderKinematics(cfg.assets.robot_urdf,self.robot.joint_names)
        if tuple(self.robot.cfg.init_state.rot)!=(1.,0.,0.,0.):raise ValueError('Force rotation assumes audited identity robot base')
        self.generation=np.zeros(self.num_envs,dtype=np.int64)
        self._sensor_age=np.zeros(self.num_envs,dtype=np.int64)
        self.calibration=[]
        import omni.replicator.core as rep
        for camera in self.cameras:
            anns=[]
            for path in camera.render_product_paths:
                ann=rep.AnnotatorRegistry.get_annotator('CameraParams');ann.attach(path);anns.append(ann)
            self.calibration.append(anns)
        self.configure_views()
        original_update=self.scene.update
        def observed_update(dt):
            original_update(dt)
            if dt>0:
                self.physics_count+=self.num_envs;self.sample_tick+=1
                if self._sampling:self._sample_kinematics_and_force()
        self.scene.update=observed_update

    def _setup_scene(self):
        # A category can have several shape distributions in the official pool.
        # Choose one deterministic geometry per requested category at scene build,
        # rather than silently spawning only the first six entries of twelve.
        from isaacsimenvs.tasks.play.utils import scene_utils
        original_generate=scene_utils.generate_handle_head_urdfs
        def balanced_generate(**kwargs):
            paths,scales=original_generate(**kwargs);selected=[]
            for kind in self.cfg.assets.handle_head_types:
                selected.append(next(i for i,path in enumerate(paths) if Path(path).name.split('_')[1]==kind))
            return [paths[i] for i in selected],[scales[i] for i in selected]
        scene_utils.generate_handle_head_urdfs=balanced_generate
        try:super()._setup_scene()
        finally:scene_utils.generate_handle_head_urdfs=original_generate
        self.cfg.student_obs.enabled=True
        hide_goal_viz_for_student_camera(self);setup_student_camera(self)
        self.cfg.student_obs.enabled=False
        self.cameras=[self.student_camera]
        cfg=self.student_camera.cfg.copy();cfg.prim_path='/World/envs/env_.*/ResearchLocalCamera'
        camera=Camera(cfg);self.scene.sensors['research_local_camera']=camera;self.cameras.append(camera)
        cfg=cfg.copy();mount=self.rig['wrist']
        import omni.usd
        root=omni.usd.get_context().get_stage().GetPrimAtPath('/World/envs/env_0/Robot')
        matches=[p for p in Usd.PrimRange(root) if p.GetName()==mount['parent_body'] and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(matches)!=1:raise RuntimeError('Wrist rigid mount unresolved')
        cfg.prim_path=str(matches[0].GetPath()).replace('/env_0/','/env_.*/')+'/ResearchWristCamera'
        cfg.offset.pos=mount['pos_parent_m'];cfg.offset.rot=mount['quat_parent_ros_wxyz'];cfg.offset.convention='ros'
        cfg.spawn.clipping_range=(.015,3.);cfg.spawn.focal_length=24.
        camera=Camera(cfg);self.scene.sensors['research_wrist_camera']=camera;self.cameras.append(camera)
        # Explicit Play-only appearance setting: generated URDF materials were lost
        # by this importer (073 RGB). Bind a visible blue material, not a
        # semantic output. Geometry, collisions and the downstream scene stay intact.
        stage=omni.usd.get_context().get_stage()
        material=UsdShade.Material.Define(stage,'/World/PlayObjectBlue')
        shader=UsdShade.Shader.Define(stage,'/World/PlayObjectBlue/Shader');shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.025,.12,.5))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.65)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        for i in range(self.num_envs):
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(f'/World/envs/env_{i}/Object')).Bind(material,UsdShade.Tokens.strongerThanDescendants)
        self.contacts=[];self.contact_paths=[]
        for name in DISTAL_BODIES:
            rigid=[p for p in Usd.PrimRange(root) if p.GetName()==name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(rigid)!=1:raise RuntimeError(f'Expected existing distal rigid body {name}')
            expr=str(rigid[0].GetPath()).replace('/env_0/','/env_.*/')
            for prim in sim_utils.find_matching_prims(expr):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
            sensor=ContactSensor(ContactSensorCfg(prim_path=expr,update_period=0.,history_length=2,track_pose=False,debug_vis=False))
            self.scene.sensors['play_force_'+name]=sensor;self.contacts.append(sensor);self.contact_paths.append(expr)

    def _sample_kinematics_and_force(self):
        # Same physical instant, one host transfer for encoders + all five forces.
        started=time.monotonic();q=self.robot.data.joint_pos
        packed=torch.cat([q,torch.cat([s.data.net_forces_w for s in self.contacts],1).flatten(1)],1).detach().cpu().numpy()
        copied=time.monotonic();pos,rot=self._fk.numpy(packed[:,:q.shape[1]])
        force=packed[:,q.shape[1]:].reshape(self.num_envs,5,3)
        valid=np.isfinite(force).all(-1)&np.isfinite(pos).all(-1)&np.isfinite(rot).all((-1,-2))
        force=np.nan_to_num(force);local=(rot.swapaxes(-1,-2)@force[...,None])[...,0]
        self._runtime_sections['sensor_host_transfer']+=copied-started
        self._runtime_sections['sensor_fk_and_rotation']+=time.monotonic()-copied
        self._samples.append({'force_w_N':force,'force_local_N':local,
            'position_base_m':pos,'rotation_base':rot,
            'time_s':np.full(self.num_envs,self.sample_tick*self.physics_dt,dtype=np.float64),
            'valid':valid,'generation':self.generation.copy()})
        self._samples=self._samples[-2:]

    def _contact_window(self):
        """Chronological two physics samples, FK and force sampled together."""
        if len(self._samples)<2:
            q=self.robot.data.joint_pos.detach().cpu().numpy();pos,rot=self._fk.numpy(q)
            return dict(force_w_N=np.zeros((self.num_envs,2,5,3),np.float32),force_local_N=np.zeros((self.num_envs,2,5,3),np.float32),
                position_base_m=np.repeat(pos[:,None],2,1),rotation_base=np.repeat(rot[:,None],2,1),
                time_s=np.full((self.num_envs,2),self.sample_tick*self.physics_dt),valid=np.zeros((self.num_envs,2,5),bool))
        result={k:np.stack([s[k] for s in self._samples],1) for k in ['force_w_N','force_local_N','position_base_m','rotation_base','time_s','valid']}
        for j,s in enumerate(self._samples):result['valid'][:,j]&=(s['generation']==self.generation)[:,None]
        result['valid']&=(self._sensor_age>=1)[:,None,None]
        return result

    def _pre_physics_step(self,actions):
        # No truth-conditioned impulse/curriculum/reward path. Native delay/PD intact.
        self._submit_wall_s=time.monotonic()
        apply_action_pipeline(self,actions)
        packed=torch.stack([self._applied_lab[:,self._perm_lab_to_canon],self._cur_targets[:,self._perm_lab_to_canon]]).detach().cpu().numpy()
        self._last_applied_commands=packed[0];self._last_joint_targets=packed[1]
    def _record_action_trace(self,actions,delay_idx,episode_start):
        # Actual robot command only; RNG/delay index is never exposed as an input.
        self._applied_lab=actions
    def _get_dones(self):
        z=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool);return z,z.clone()
    def _get_rewards(self):return torch.zeros(self.num_envs,device=self.device)
    def _get_observations(self):return {}
    def _reset_idx(self,ids):
        self.reset_count+=self.num_envs if ids is None else len(ids)
        super()._reset_idx(ids)
        if hasattr(self,'generation'):
            ix=np.arange(self.num_envs) if ids is None else np.asarray(ids.cpu(),dtype=int)
            self.generation[ix]+=1;self._sensor_age[ix]=0
    def configure_views(self):
        for camera,(eye,target) in zip(self.cameras,self.rig['fixed_views']):
            camera.set_world_poses_from_view(torch.tensor([eye],device=self.device)+self.scene.env_origins,
                torch.tensor([target],device=self.device)+self.scene.env_origins)
    def reset_legal(self,seed=None,ids=None):
        if ids is None:super().reset(seed=seed)
        else:
            self._reset_idx(torch.as_tensor(ids,device=self.device,dtype=torch.long));self.scene.write_data_to_sim();self.sim.forward()
        self.configure_views();self.sim.render();self._camera_cache=None
        return self.packet()
    def step_legal(self,action):
        a=np.asarray(action,dtype=np.float32)
        if a.shape!=(self.num_envs,29) or not np.isfinite(a).all():raise ValueError('Invalid action')
        self._sampling=True;self._samples=[];self.control_count+=self.num_envs
        self._runtime_sections=dict(sensor_host_transfer=0.,sensor_fk_and_rotation=0.);native_started=time.monotonic()
        super().step(torch.as_tensor(np.clip(a,-1,1),device=self.device));self._sampling=False;self._sensor_age+=1
        if len(self._samples)!=2:raise RuntimeError('Expected exactly two physics samples per control')
        self._runtime_sections['native_simulation_step']=time.monotonic()-native_started
        return self.packet()
    def packet(self):
        # Combine small encoder transfers; values still come from this physics step.
        started=time.monotonic()
        joints=torch.stack([self.robot.data.joint_pos[:,self._perm_lab_to_canon],self.robot.data.joint_vel[:,self._perm_lab_to_canon]]).detach().cpu().numpy()
        camera_started=time.monotonic()
        # Read RGB only after a real render; cache retains capture time and pose.
        if getattr(self,'_camera_cache',None) is None or self._sim_step_counter % self.cfg.sim.render_interval==0:
            images=[];frames=[]
            for c in self.cameras:
                c.update(0.,force_recompute=True)
                images.append(c.data.output['rgb'][...,:3]);frames.append(c.frame)
            self._camera_cache=dict(rgb=torch.stack(images,1).cpu().numpy(),camera_frame=torch.stack(frames,1).cpu().numpy(),
                camera_time_s=np.full(self.num_envs,self.sample_tick*self.physics_dt),camera_qpos=joints[0].copy())
        result=dict(**self._camera_cache,applied_commands=getattr(self,'_last_applied_commands',np.zeros((self.num_envs,29))),joint_targets_rad=getattr(self,'_last_joint_targets',np.zeros((self.num_envs,29))),qpos=joints[0],qvel=joints[1],
            time_s=np.full(self.num_envs,self.sample_tick*self.physics_dt),generation=self.generation.copy(),tactile=self._contact_window(),submit_wall_s=getattr(self,'_submit_wall_s',None))
        self._runtime_sections=getattr(self,'_runtime_sections',{})
        self._runtime_sections.update(packet_joints=camera_started-started,packet_camera_and_tactile=time.monotonic()-camera_started)
        result['packet_ready_wall_s']=time.monotonic()
        return result
    def public_spec(self):
        return dict(generated_asset_files=[str(p) for p in self._object_urdf_paths],spawned_asset_files=[str(self._object_urdf_paths[i%len(self._object_urdf_paths)]) for i in range(self.num_envs)],joint_names=JOINT_NAMES_CANONICAL,joint_limits_rad=self.robot.data.soft_joint_pos_limits[0,self._perm_lab_to_canon].cpu().numpy().tolist(),
            native_action_delay_control_steps=list(range(self.cfg.domain_randomization.action_delay_max)),step_dt=self.step_dt,physics_dt=self.physics_dt,rig=self.rig,robot_base_pos=self.robot.cfg.init_state.pos,robot_base_rot=self.robot.cfg.init_state.rot,
            play_visible_material='uniform visible blue .025 .12 .5; explicit Play appearance simplification, no cross-color claim',contact_bodies=list(DISTAL_BODIES),contact_paths=self.contact_paths,contact_units='N',contact_kind='aggregate normal resultant; no contact identity or friction',
            camera_configs=[c.cfg.to_dict() for c in self.cameras])
    def camera_parameters(self,index):
        origin=self.scene.env_origins[index].cpu().numpy();shift=np.eye(4);shift[:3,3]=origin
        result=[]
        for anns in self.calibration:
            d={k:np.asarray(v).tolist() for k,v in anns[index].get_data().items() if k in ('cameraViewTransform','cameraProjection','cameraFocalLength','cameraAperture','renderProductResolution')}
            view=np.asarray(d['cameraViewTransform']).reshape(4,4).T@shift
            d['cameraViewTransform']=view.T.ravel().tolist();result.append([d])
        return result

def make_play(seed=1300000,num_envs=1,object_types=None,device="cuda:0"):
    cfg=PlayEnvCfg();cfg.from_dict(yaml.safe_load((ROOT/'vendor/play2perfect/isaacsimenvs/cfg/task/Play.yaml').read_text()))
    cfg.sim.dt=1/120;cfg.decimation=2;cfg.sim.render_interval=12
    cfg.seed=seed;cfg.scene.num_envs=num_envs;cfg.scene.env_spacing=8.;cfg.sim.device=device
    cfg.assets.robot_urdf=str(ROOT/'vendor/play2perfect/assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf')
    cfg.assets.table_urdf=str(ROOT/'vendor/play2perfect/assets/urdf/table_narrow.urdf')
    cfg.assets.handle_head_types=object_types or ['hammer','screwdriver','marker','spatula','eraser','brush']
    cfg.assets.num_assets_per_type=1;cfg.assets.shuffle_assets=False
    s=cfg.student_obs;s.enabled=False;s.image_modality='rgb';s.camera_backend='standard';s.image_width=s.image_input_width=448;s.image_height=s.image_input_height=252
    s.focal_length=40.;s.horizontal_aperture_offset=s.vertical_aperture_offset=0.
    cfg.sim.render.rendering_mode='performance';cfg.sim.render.antialiasing_mode='Off'
    return RGBTactilePlay(cfg)
