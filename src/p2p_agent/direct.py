"""Independent native-command actor and causal, RGB-only handoff observations.

No base action, program stage, teacher, simulator or privileged fields enter A.
The optional own-program distillation is an explicitly separate training step.
"""
from collections import deque
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear
from .kinematics import Kinematics
from .vision import red_blob, estimate_bar, three_view_calibration
from .object_geometry import fit_lpeg
from .receiver_top import estimate_receiver_top


class Tracker:
    def __init__(self, spec, calibration):
        self.spec=spec; self.calibration=calibration; self.kin=Kinematics(spec); self.reward_variant='comotion'
        self.limits=np.asarray(spec['joint_limits_rad']); self.reset()

    def reset(self):
        self.last_action=np.zeros(29); self.estimate=None; self.estimate_tick=-1000
        self.last_frame=None; self.tick=0; self.reference=[]; self.window=deque(maxlen=12)
        self.origin=None; self.minimum_wrist_z=float('inf'); self.z0=None; self.stable=False; self.fresh=False; self.max_lift=0.
        self.previous_potential=0.; self.trace={}; self.last_reward_key=None; self.ever_stable=False; self.lift_comotion=False; self.comotion_tick=None

    def update(self, packet):
        q=packet['qpos'][0].astype(float); self.fk=self.kin.fk(q); self.wrist=self.fk['iiwa14_link_7']
        self.grip=(self.wrist@np.r_[0.,-.08,.235,1.])[:3]
        self.minimum_wrist_z=min(self.minimum_wrist_z,float(self.wrist[2,3]))
        if self.origin is None:self.origin=self.wrist[:3,3].copy()
        key=tuple(np.asarray(packet['camera_frame']).ravel().tolist())
        self.fresh=False
        if self.tick%6==0 and key!=self.last_frame:
            self.last_frame=key; self.fresh=True
            e=estimate_bar(packet['rgb'][0],self.calibration)
            if e is not None and .20<e['span']<.36 and e['voxels']>=200:
                self.estimate=e; self.estimate_tick=self.tick
                if self.tick<=60:self.reference.append(e['z_low'])
                if self.reference:self.z0=float(np.median(self.reference))
                local_center=self.wrist[:3,:3].T@(e['center']-self.wrist[:3,3])
                self.window.append((self.tick,e['z_low'],local_center,self.wrist[:3,3].copy(),e['center'].copy()))
            else:self.window.clear()
        age=self.tick-self.estimate_tick
        lift=0. if self.estimate is None or self.z0 is None else self.estimate['z_low']-self.z0
        recent=list(self.window)[-6:]
        if age>30 or lift<.015:self.lift_comotion=False
        if len(recent)==6 and age==0:
            first,last=recent[0],recent[-1]
            if (last[0]-first[0]>=30 and last[4][2]-first[4][2]>.015 and last[3][2]-first[3][2]>.010
                and last[1]-first[1]>.015 and np.linalg.norm(last[2]-first[2])<.012):
                self.lift_comotion=True;self.comotion_tick=self.tick
        stable=(self.lift_comotion and len(recent)==6 and recent[-1][0]-recent[0][0]>=30 and age<=6
                and self.tick>60 and min(x[1]-self.z0 for x in recent)>.035
                and np.max(np.std([x[2] for x in recent],axis=0))<.018
                and self.wrist[2,3]-self.minimum_wrist_z>.025)
        self.stable=bool(stable); self.ever_stable|=self.stable
        if age<=6:self.max_lift=max(self.max_lift,lift)
        self.trace={'fresh_estimate':bool(self.fresh and age==0),'estimate_tick':self.estimate_tick,
                    'estimate_age_steps':age,'lift_proxy_m':float(lift),'stable_proxy':self.stable,'lift_comotion_verified':self.lift_comotion,'comotion_tick':self.comotion_tick,
                    'window_unique_frames':len(recent),'reference_ready':len(self.reference)>=3,'wrist_rise_from_observed_min_m':float(self.wrist[2,3]-self.minimum_wrist_z),
                    'center_rgb':None if self.estimate is None else self.estimate['center'].tolist()}
        self.tick+=1
        return self.trace

    def features(self, packet):
        q=packet['qpos'][0]; v=packet['qvel'][0]; lim=self.limits
        values=[np.clip(2*(q-lim[:,0])/(lim[:,1]-lim[:,0])-1,-2,2),np.clip(v/5,-2,2),self.last_action]
        for im in packet['rgb'][0]:
            b=red_blob(im); h,w=im.shape[:2]
            if b is None:values.append(np.zeros(7))
            else:
                xy=b['points']/[w,h];cov=np.cov(xy.T)
                values.append(np.r_[b['center']/[w,h],b['area']/(w*h)*20,cov[0,0]*20,cov[0,1]*20,cov[1,1]*20,1.])
        e=self.estimate; valid=e is not None and self.tick-self.estimate_tick<=12
        values.append(np.r_[(e['center']-self.grip)*10 if valid else np.zeros(3),
                            e['axis_3d'] if valid else np.zeros(3),
                            self.trace['lift_proxy_m']*5 if valid else 0.,float(valid),
                            min((self.tick-self.estimate_tick)/60,2),
                            (self.wrist[:3,3]-self.origin)*5,min(self.tick/600,3),float(len(self.reference)>=3)])
        return np.clip(np.concatenate(values),-5,5).astype(np.float32)

    def observe_action(self, action):self.last_action=np.asarray(action).reshape(29).copy()

    def reward(self, success=False):
        r=10.*float(success)
        # A visual estimate contributes once, never once per reread of its cache.
        if self.trace['fresh_estimate'] and self.estimate_tick!=self.last_reward_key:
            self.last_reward_key=self.estimate_tick
            d=float(np.linalg.norm(self.estimate['center']-self.grip))
            potential=np.exp(-d/.08)+(5*max(0.,min(self.trace['lift_proxy_m']-.025,.15)) if self.lift_comotion else 0.)
            pinch=0.
            if self.reward_variant=='pinch':
                tips=np.array([self.fk[n][:3,3] for n in ['left_thumb_fingertip','left_index_fingertip','left_middle_fingertip']])
                cloud=self.estimate['cloud_rgb'];distances=np.sqrt(((cloud[:,None,:]-tips[None,:,:])**2).sum(-1)).min(0)
                axis=self.estimate['axis_3d'];relative=tips-self.estimate['center'];radial=relative-np.outer(relative@axis,axis)
                for i in [1,2]:
                    opposite=max(0.,-float(radial[0]@radial[i])/(np.linalg.norm(radial[0])*np.linalg.norm(radial[i])+1e-8))
                    same_section=np.exp(-((tips[0]-tips[i])@axis/.05)**2)
                    pinch=max(pinch,float(np.exp(-(distances[0]+distances[i])/.03)*opposite*same_section))
                potential+=.75*pinch
            self.trace['pinch_proxy']=pinch
            r+=2*(potential-self.previous_potential)+.15*float(self.stable)
            self.previous_potential=potential
        return r


class DirectActorCritic(nn.Module):
    def __init__(self,n,action_dim=29):
        super().__init__(); self.feature_dim=n; self.action_dim=action_dim
        self.actor=nn.Sequential(nn.Linear(n,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,action_dim))
        self.critic=nn.Sequential(nn.Linear(n,256),nn.Tanh(),nn.Linear(256,128),nn.Tanh(),nn.Linear(128,1))
        self.logstd=nn.Parameter(torch.full((action_dim,),-1.8))
        nn.init.zeros_(self.actor[-1].weight);nn.init.zeros_(self.actor[-1].bias)
    def distribution(self,x):return torch.distributions.Normal(self.actor(x),self.logstd.clamp(-3.5,-.5).exp())
    def value(self,x):return self.critic(x).squeeze(-1)
    def command(self,x):return torch.tanh(self.actor(x))


class TransportB:
    """Lawful program B: RGB-derived attachment, actual-action hand hold, native IK.

    Shadow evaluation never executes a second command or updates on imagined states.
    """
    def __init__(self,spec,calibration):
        self.spec=spec;self.calibration=calibration;self.kin=Kinematics(spec)
        self.limits=np.asarray(spec['joint_limits_rad']);self.reset()
    def reset(self):
        self.hole=None;self.attachment=None;self.hand=None;self.active=False;self.stage='shadow'
        self.phase=0;self.settled=0;self.trace={};self.last_action=None;self.initial_distance=None;self.stage_start=0;self.settled_since=None;self.initial_object_rotation=None
    def observe_action(self,action):self.last_action=np.asarray(action).reshape(29).copy()
    def release(self):self.active=False;self.attachment=None;self.hand=None;self.stage='shadow';self.settled=0
    def act(self,packet,tracker):
        q=packet['qpos'][0].astype(float);w=tracker.wrist
        hold=np.zeros(29,dtype=np.float32)
        hold[7:]=tracker.last_action[7:] if self.last_action is not None else np.clip(2*(q[7:]-self.limits[7:,0])/(self.limits[7:,1]-self.limits[7:,0])-1,-1,1)
        if tracker.fresh and (self.hole is None or tracker.tick%60==1):
            c=three_view_calibration(self.calibration,self.spec,tracker.fk)
            h=estimate_receiver_top(packet['rgb'][0],c,height_support=(.58,.60))
            if h is not None:self.hole=h['opening_center'].copy()
        e=tracker.estimate
        if not self.active and tracker.trace['fresh_estimate'] and e is not None and tracker.trace['lift_proxy_m']>.025:
            fit=fit_lpeg(e['cloud_rgb'])
            if fit is not None and fit['fit_rmse_m']<.016:
                self.attachment=np.linalg.inv(w)@fit['transform'];self.hand=hold[7:].copy();self.initial_object_rotation=fit['transform'][:3,:3].copy()
        ready=(self.attachment is not None and self.hole is not None and tracker.trace['estimate_age_steps']<=12)
        if not ready:
            self.trace={'ready':False,'stage':self.stage,'hole_visible':self.hole is not None};return hold
        self.phase=max(0,tracker.tick-1-self.stage_start)
        obj=np.eye(4);obj[:3,:3]=Rotation.from_euler('y',-np.pi/2).as_matrix()
        # Begin B with translation at the observed grasp orientation; then align.
        current_object=w@self.attachment
        if self.stage in ('shadow','carry') and np.linalg.norm(current_object[:2,3]-self.hole[:2])>.035:
            obj[:3,:3]=self.initial_object_rotation
        obj[:3,3]=self.hole+[0,0,.076 if self.stage=='insert' else .126]
        target=obj@np.linalg.inv(self.attachment)
        if self.stage=='insert':
            target[0,3]+=.0015*np.sin(self.phase*.12);target[1,3]+=.0015*np.cos(self.phase*.12)
        if self.stage=='retract':target[2,3]+=.15
        _,j=self.kin.wrist_jacobian(q)
        err=np.r_[(target[:3,3]-w[:3,3])*2,Rotation.from_matrix(target[:3,:3]@w[:3,:3].T).as_rotvec()*2]
        wt=np.diag([5.,5.,5.,1.,1.,1.]);lo=np.maximum(-.15,(self.limits[:7,0]+.005-q[:7])*2);hi=np.minimum(.15,(self.limits[:7,1]-.005-q[:7])*2);lo=np.minimum(lo,hi-1e-6)
        vel=lsq_linear(np.r_[wt@j,.05*np.eye(7)],np.r_[wt@err,np.zeros(7)],bounds=(lo,hi),tol=1e-5).x
        hold[:7]=np.clip(vel/.15,-1,1);hold[7:]=self.hand
        dist=float(np.linalg.norm(target[:3,3]-w[:3,3])); angle=float(np.linalg.norm(err[3:])/2)
        if self.active:
            inside=dist<.014 and angle<.1 and np.linalg.norm(current_object[:2,3]-self.hole[:2])<=.035
            if inside and self.settled_since is None:self.settled_since=tracker.tick-1
            if not inside:self.settled_since=None
            self.settled=0 if self.settled_since is None else tracker.tick-1-self.settled_since
            if self.stage=='carry' and self.settled>=20:self.stage='insert';self.stage_start=tracker.tick-1;self.settled_since=None
            elif self.stage=='insert' and self.settled>=35:self.stage='retract';self.stage_start=tracker.tick-1;self.settled_since=None
        if self.stage=='retract':hold[7:]=np.clip(2*(0-self.limits[7:,0])/(self.limits[7:,1]-self.limits[7:,0])-1,-1,1)
        self.trace={'ready':True,'stage':self.stage,'target_distance_m':dist,'target_angle_rad':angle,'hole_rgb':self.hole.tolist()}
        return hold


class Handoff:
    def __init__(self,mode):self.mode=mode;self.reset()
    def reset(self):
        self.owner='A';self.start=None;self.bridge=None;self.events=[];self.bad=0;self.takeover_tick=None;self.start_wrist=None;self.start_distance=None;self.valid_after=0;self.post_success=False;self.ever_stable=False;self.start_object=None;self.start_object_goal_distance=None;self.attempts=[];self.current_attempt=None;self.fixed_ticks=0;self.start_local_center=None;self.uncertain_frames=0;self.cooldown_until=0
    def select(self,a,b,tracker,policy_b):
        self.ever_stable|=tracker.stable
        ready=policy_b.trace.get('ready',False)
        lift=tracker.trace['lift_proxy_m']; age=tracker.trace['estimate_age_steps']
        eligible=tracker.tick-1>=self.cooldown_until
        self.fixed_ticks=self.fixed_ticks+1 if eligible and ready and lift>.04 and age<=12 else 0
        trigger=(self.fixed_ticks>=12) if self.mode=='fixed' else (eligible and ready and tracker.stable and tracker.trace['fresh_estimate'] and np.linalg.norm(a[:7]-b[:7])<4.5)
        if self.mode=='none':trigger=False
        tick=tracker.tick-1
        if self.owner=='A' and trigger:
            self.owner='B';self.start=tick;self.bridge=tracker.last_action.copy();policy_b.active=True;policy_b.stage='carry';policy_b.stage_start=tick
            self.takeover_tick=tick;self.start_wrist=tracker.wrist[:3,3].copy();self.start_distance=policy_b.trace.get('target_distance_m')
            self.start_object=None if tracker.estimate is None else tracker.estimate['center'].copy()
            self.start_local_center=tracker.window[-1][2].copy() if getattr(tracker,'window',None) else None;self.uncertain_frames=0
            self.start_object_goal_distance=None if self.start_object is None or policy_b.hole is None else float(np.linalg.norm(self.start_object-(policy_b.hole+np.array([0.,0.,.126]))))
            self.events.append({'event':'takeover','step':tick,'mode':self.mode,'lift':lift,'stable':tracker.stable,'candidate_delta':float(np.linalg.norm(a-b))})
            self.current_attempt={'step':tick,'outcome':'pending','fresh_observations':0,'stable_observations':0}
            self.attempts.append(self.current_attempt)
        if self.owner=='B':
            if tracker.trace['fresh_estimate']:
                self.current_attempt['fresh_observations']+=1;self.current_attempt['stable_observations']+=int(tracker.stable)
            # Distinct new bad estimates, or a timed sensor/geometry outage.
            slip=0.
            if tracker.trace['fresh_estimate']:
                if self.start_local_center is not None and tracker.window:slip=float(np.linalg.norm(tracker.window[-1][2]-self.start_local_center))
                self.bad=self.bad+1 if lift<.015 or slip>.030 else 0
                self.uncertain_frames=self.uncertain_frames+1 if not tracker.stable else 0
            if self.bad>=2 or age>30 or self.uncertain_frames>=6:
                self.events.append({'event':'recover','step':tick,'reason':('relative_slip' if slip>.030 else 'low_lift') if self.bad>=2 else ('unobserved' if age>30 else 'unstable_window'),'relative_slip_proxy_m':slip,'uncertain_new_frames':self.uncertain_frames})
                self.current_attempt.update(outcome='recovery_after_proxy_progress' if self.current_attempt['outcome']=='confirmed_proxy' else 'recovery',end_step=tick)
                self.owner='A';self.bad=0;policy_b.release();self.valid_after=0;self.fixed_ticks=0;self.cooldown_until=tick+30
                if slip>.030 or lift<.015:
                    if hasattr(tracker,'lift_comotion'):tracker.lift_comotion=False
                return a,'A_recovery'
            if tick-self.start>=30 and tracker.stable and self.start_distance is not None:
                progress=self.start_distance-policy_b.trace.get('target_distance_m',self.start_distance)
                object_progress=(0. if self.start_object_goal_distance is None or tracker.estimate is None else self.start_object_goal_distance-float(np.linalg.norm(tracker.estimate['center']-(policy_b.hole+np.array([0.,0.,.126])))))
                object_motion=(0. if self.start_object is None or tracker.estimate is None else float(np.linalg.norm(tracker.estimate['center']-self.start_object)))
                if progress>.02 and object_progress>.015 and object_motion>.02 and np.linalg.norm(tracker.wrist[:3,3]-self.start_wrist)>.02:
                    self.post_success=True
                    if self.current_attempt['outcome']=='pending':
                        self.current_attempt.update(outcome='confirmed_proxy',confirmation_step=tick,object_progress_m=object_progress,object_motion_m=object_motion)
                        self.events.append({'event':'post_stable_progress_proxy','step':tick})
            if self.mode=='continuous' and tick-self.start<18:
                u=(tick-self.start+1)/18;s=u*u*(3-2*u)
                return ((1-s)*self.bridge+s*b).astype(np.float32),'connector'
            return b,'B'
        return a,'A'
