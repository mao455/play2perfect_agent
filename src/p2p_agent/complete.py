"""Tight-Insertion program: learned grasp followed by RGB/FK object transport and insertion."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares,lsq_linear
from .baseline import VisualGrasp
from .vision import estimate_bar,estimate_hole,three_view_calibration
from .aperture import estimate_aperture,stereo_aperture_candidates
from .silhouette_pose import fit_rgb_pose
from .receiver_top import estimate_receiver_top
from .object_geometry import fit_lpeg

class CompleteInsertion(VisualGrasp):
    def __init__(self,spec,calibration,controller='complete'):
        self.controller=controller
        super().__init__(spec,calibration,variant='visual_v7' if controller in ('complete_v3','complete_v4') else 'visual_v2')
    def reset(self):
        super().reset()
        self.hole=None;self.hole_observations=[];self.hole_tracks=[];self.object_wrist=None;self.object_packet=None;self.object_estimate=None;self.z_reference=None
        self.enable_residual=True;self.last_action=None;self.attachment=None
        self.rgb_pose=None;self.rgb_pose_tick=-1000;self.rgb_pose_rmse=None
        self.hold_hand=None;self.task_ticks=0;self.stable_ticks=0;self.phase_ticks=0
    def observe_action(self,action):
        self.last_action=action.copy()
    def act(self,packet):
        q=packet['qpos'][0].astype(float);fk=self.kin.fk(q);wrist=fk['iiwa14_link_7']
        self.task_ticks+=1
        if self.task_ticks%12==1:
            e=estimate_bar(packet['rgb'][0],self.calibration)
            if e is not None and e['span']>.20 and e['voxels']>300:
                self.object_estimate=e;self.object_wrist=wrist.copy();self.object_packet=packet
            if self.task_ticks<120:
                if self.controller in ('complete_v2','complete_v3','complete_v4'):
                    pc=three_view_calibration(self.calibration,self.spec,fk)
                    if self.controller=='complete_v4':
                        h=estimate_receiver_top(packet['rgb'][0],pc,height_support=(.58,.60))
                        if h is None:h=estimate_aperture(packet['rgb'][0],pc,height_support=(.58,.60))
                    else:h=estimate_aperture(packet['rgb'][0],pc)
                    if h is not None:
                        self.hole_observations.append(h)
                        best=min(self.hole_observations,key=lambda z:(z['reprojection_rmse_px']+.15)/np.sqrt(z['pixels']))
                        self.hole=best['opening_center'].copy()
                    if self.controller in ('complete_v3','complete_v4') and self.hole is None:
                        for cand in stereo_aperture_candidates(packet['rgb'][0],three_view_calibration(self.calibration,self.spec,fk)):
                            cand['tick']=self.task_ticks;self.hole_tracks.append(cand)
                        for cand in self.hole_tracks:
                            group=[z for z in self.hole_tracks if np.linalg.norm(z['opening_center']-cand['opening_center'])<.008]
                            if len({z['tick'] for z in group})>=3:
                                self.hole=np.median([z['opening_center'] for z in group],axis=0);break
                elif self.hole is None:
                    h=estimate_hole(packet['rgb'][0],self.calibration)
                    if h is not None and h['candidate_pairs']==1:self.hole=h['opening_center'].copy()
            if 30<self.task_ticks<100 and self.object_estimate is not None:
                self.z_reference=self.object_estimate['z_low']
        if self.stage in ('approach','close','lift'):
            base=super().act(packet)
            e=self.object_estimate
            if self.stage=='lift' and e is not None and self.z_reference is not None and self.hole is not None:
                raised=e['z_low']>self.z_reference+.04
                self.stable_ticks=self.stable_ticks+1 if raised else 0
                if self.stable_ticks>=12:
                    fit=fit_lpeg(e['cloud_rgb'])
                    if fit is not None and fit['fit_rmse_m']<.016:
                        if self.controller in ('complete_v3','complete_v4'):
                            pf=self.object_packet;pc=three_view_calibration(self.calibration,self.spec,self.kin.fk(pf['qpos'][0].astype(float)))
                            refined=fit_rgb_pose(pf['rgb'][0],pc,fit['transform'])
                            if refined is not None and refined['rgb_rmse_px']<3:
                                fit['transform']=refined['transform'];self.rgb_pose=refined['transform'].copy();self.rgb_pose_tick=self.task_ticks;self.rgb_pose_rmse=refined['rgb_rmse_px']
                            self.attachment=np.linalg.inv(self.object_wrist)@fit['transform']
                        else:self.attachment=np.linalg.inv(wrist)@fit['transform']
                        self.hold_hand=(self.last_action if self.last_action is not None else base)[0,7:].copy()
                        self.stage='carry';self.phase_ticks=0;self.enable_residual=False;self.qtarget=None
                        self.trace.update(pose_fit_rmse_m=fit['fit_rmse_m'],attachment_rgb_fk=self.attachment.tolist(),hole_rgb=self.hole.tolist(),handoff='RGB rise plus FK attachment estimate')
            return base
        self.phase_ticks+=1
        if self.controller in ('complete_v3','complete_v4') and self.task_ticks%30==0:
            predicted=wrist@self.attachment
            fit=fit_rgb_pose(packet['rgb'][0],three_view_calibration(self.calibration,self.spec,fk),predicted)
            if fit is not None and fit['rgb_rmse_px']<3:
                dt=np.linalg.norm(fit['transform'][:3,3]-predicted[:3,3])
                dr=Rotation.from_matrix(fit['transform'][:3,:3]@predicted[:3,:3].T).magnitude()
                self.rgb_pose=fit['transform'].copy();self.rgb_pose_tick=self.task_ticks;self.rgb_pose_rmse=fit['rgb_rmse_px']
                if dt<.04 and dr<.5:self.attachment=np.linalg.inv(wrist)@fit['transform']
        # Static task definition: object +X is up, free -X tip enters the hole.
        desired_obj=np.eye(4);desired_obj[:3,:3]=Rotation.from_euler('y',-np.pi/2).as_matrix()
        offset=.126 if self.stage=='carry' else .076
        desired_obj[:3,3]=self.hole+np.array([0,0,offset])
        desired_wrist=desired_obj@np.linalg.inv(self.attachment)
        if self.stage=='insert':
            # Small causal search around the RGB-estimated aperture, no contact/force truth.
            ramp=min(self.phase_ticks/180.,1.)
            desired_wrist[0,3]+=.0015*ramp*np.sin(self.phase_ticks*.12)
            desired_wrist[1,3]+=.0015*ramp*np.cos(self.phase_ticks*.12)
        if self.stage=='retract':desired_wrist[2,3]+=.15
        if self.qtarget is None or self.task_ticks%12==0:
            def residual(qa):
                qq=q.copy();qq[:7]=qa;t=self.kin.fk(qq)['iiwa14_link_7']
                return np.r_[(t[:3,3]-desired_wrist[:3,3])*6,
                    Rotation.from_matrix(desired_wrist[:3,:3]@t[:3,:3].T).as_rotvec(),.01*(qa-q[:7])]
            lo=self.limits[:7,0]+.01;hi=self.limits[:7,1]-.01
            self.qtarget=least_squares(residual,np.clip(q[:7],lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=40).x
        a=np.zeros((1,29),np.float32);a[0,:7]=np.clip((self.qtarget-q[:7])*8,-1,1);a[0,7:]=self.hold_hand
        if self.controller in ('complete_v2','complete_v3','complete_v4'):
            _,jac=self.kin.wrist_jacobian(q)
            err=np.r_[(desired_wrist[:3,3]-wrist[:3,3])*2,Rotation.from_matrix(desired_wrist[:3,:3]@wrist[:3,:3].T).as_rotvec()*2]
            weights=np.diag([5.,5.,5.,1.,1.,1.])
            low=np.maximum(-.15,(self.limits[:7,0]+.005-q[:7])*2)
            high=np.minimum(.15,(self.limits[:7,1]-.005-q[:7])*2)
            low=np.minimum(low,high-1e-6)
            vel=lsq_linear(np.r_[weights@jac,.05*np.eye(7)],np.r_[weights@err,np.zeros(7)],bounds=(low,high),tol=1e-5).x
            a[0,:7]=np.clip(vel/.15,-1,1)
        distance=float(np.linalg.norm(wrist[:3,3]-desired_wrist[:3,3]))
        angle=float(Rotation.from_matrix(desired_wrist[:3,:3]@wrist[:3,:3].T).magnitude())
        if self.stage=='carry' and distance<.014 and angle<.10:
            self.stable_ticks+=1
            if self.stable_ticks>=20:self.stage='insert';self.phase_ticks=0;self.stable_ticks=0
        elif self.stage=='insert' and distance<.01 and angle<.10:
            self.stable_ticks+=1
            if self.stable_ticks>=35:self.stage='retract';self.phase_ticks=0
        else:self.stable_ticks=0
        if self.stage=='retract':a[0,7:]=np.clip(2*(0-self.limits[7:,0])/(self.limits[7:,1]-self.limits[7:,0])-1,-1,1)
        self.trace={'stage':self.stage,'distance':distance,'rotation':angle,'hole_rgb':self.hole.tolist(),
            'attachment_source':'RGB L-geometry fit plus encoder FK','attachment_rgb_fk':self.attachment.tolist(),'desired_wrist':desired_wrist.tolist(),'qtarget':self.qtarget.tolist()}
        return a
