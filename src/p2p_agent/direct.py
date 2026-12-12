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
        self.spec=spec; self.calibration=calibration; self.kin=Kinematics(spec)
        self.limits=np.asarray(spec['joint_limits_rad']); self.reset()

    def reset(self):
        self.last_action=np.zeros(29); self.estimate=None; self.estimate_tick=-1000
        self.last_frame=None; self.tick=0; self.reference=[]; self.window=deque(maxlen=12)
        self.origin=None; self.z0=None; self.stable=False; self.fresh=False; self.max_lift=0.
        self.previous_potential=0.; self.trace={}; self.last_reward_key=None; self.ever_stable=False

    def update(self, packet):
        q=packet['qpos'][0].astype(float); self.fk=self.kin.fk(q); self.wrist=self.fk['iiwa14_link_7']
        self.grip=(self.wrist@np.r_[0.,-.08,.235,1.])[:3]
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
                self.window.append((self.tick,e['z_low'],e['center']-self.grip,self.wrist[:3,3].copy()))
            else:self.window.clear()
        age=self.tick-self.estimate_tick
        lift=0. if self.estimate is None or self.z0 is None else self.estimate['z_low']-self.z0
        recent=list(self.window)[-6:]
        stable=(len(recent)==6 and recent[-1][0]-recent[0][0]>=30 and age<=6
                and self.tick>60 and min(x[1]-self.z0 for x in recent)>.035
                and np.max(np.std([x[2] for x in recent],axis=0))<.018
                and self.wrist[2,3]-self.origin[2]>.025)
        self.stable=bool(stable); self.ever_stable|=self.stable
        if age<=6:self.max_lift=max(self.max_lift,lift)
        self.trace={'fresh_estimate':bool(self.fresh and age==0),'estimate_tick':self.estimate_tick,
                    'estimate_age_steps':age,'lift_proxy_m':float(lift),'stable_proxy':self.stable,
                    'window_unique_frames':len(recent),'reference_ready':len(self.reference)>=3,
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
            potential=np.exp(-d/.08)+5*max(0.,min(self.trace['lift_proxy_m']-.025,.15))
            r+=2*(potential-self.previous_potential)+.15*float(self.stable)
            self.previous_potential=potential
        return r


class DirectActorCritic(nn.Module):
    def __init__(self,n):
        super().__init__(); self.feature_dim=n
        self.actor=nn.Sequential(nn.Linear(n,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,29))
        self.critic=nn.Sequential(nn.Linear(n,256),nn.Tanh(),nn.Linear(256,128),nn.Tanh(),nn.Linear(128,1))
        self.logstd=nn.Parameter(torch.full((29,),-1.8))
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
        self.phase=0;self.settled=0;self.trace={};self.last_action=None;self.initial_distance=None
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
                self.attachment=np.linalg.inv(w)@fit['transform'];self.hand=hold[7:].copy()
        ready=(self.attachment is not None and self.hole is not None and tracker.trace['estimate_age_steps']<=12)
        if not ready:
            self.trace={'ready':False,'stage':self.stage,'hole_visible':self.hole is not None};return hold
        obj=np.eye(4);obj[:3,:3]=Rotation.from_euler('y',-np.pi/2).as_matrix()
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
            self.phase+=1;self.settled=self.settled+1 if dist<.014 and angle<.1 else 0
            if self.stage=='carry' and self.settled>=20:self.stage='insert';self.phase=0;self.settled=0
            elif self.stage=='insert' and self.settled>=35:self.stage='retract';self.phase=0
        if self.stage=='retract':hold[7:]=np.clip(2*(0-self.limits[7:,0])/(self.limits[7:,1]-self.limits[7:,0])-1,-1,1)
        self.trace={'ready':True,'stage':self.stage,'target_distance_m':dist,'target_angle_rad':angle,'hole_rgb':self.hole.tolist()}
        return hold


class Handoff:
    def __init__(self,mode):self.mode=mode;self.reset()
    def reset(self):
        self.owner='A';self.start=None;self.bridge=None;self.events=[];self.bad=0;self.takeover_tick=None;self.start_wrist=None;self.start_distance=None;self.valid_after=0;self.post_success=False;self.ever_stable=False
    def select(self,a,b,tracker,policy_b):
        self.ever_stable|=tracker.stable
        ready=policy_b.trace.get('ready',False)
        lift=tracker.trace['lift_proxy_m']; age=tracker.trace['estimate_age_steps']
        trigger=(ready and lift>.04) if self.mode=='fixed' else (ready and tracker.stable and np.linalg.norm(a[:7]-b[:7])<4.5)
        if self.mode=='none':trigger=False
        tick=tracker.tick-1
        if self.owner=='A' and trigger:
            self.owner='B';self.start=tick;self.bridge=tracker.last_action.copy();policy_b.active=True;policy_b.stage='carry'
            self.takeover_tick=tick;self.start_wrist=tracker.wrist[:3,3].copy();self.start_distance=policy_b.trace.get('target_distance_m')
            self.events.append({'event':'takeover','step':tick,'mode':self.mode,'lift':lift,'stable':tracker.stable,'candidate_delta':float(np.linalg.norm(a-b))})
        if self.owner=='B':
            # Distinct new bad estimates, or a timed sensor/geometry outage.
            if tracker.trace['fresh_estimate']:self.bad=self.bad+1 if lift<.015 else 0
            if self.bad>=2 or age>30:
                self.events.append({'event':'recover','step':tick,'reason':'low_lift' if self.bad>=2 else 'unobserved'})
                self.owner='A';self.bad=0;policy_b.release();self.valid_after=0
                return a,'A_recovery'
            if tick-self.start>=30 and tracker.stable and self.start_distance is not None:
                progress=self.start_distance-policy_b.trace.get('target_distance_m',self.start_distance)
                if progress>.02 and np.linalg.norm(tracker.wrist[:3,3]-self.start_wrist)>.02:self.post_success=True
            if self.mode=='continuous' and tick-self.start<18:
                u=(tick-self.start+1)/18;s=u*u*(3-2*u)
                return ((1-s)*self.bridge+s*b).astype(np.float32),'connector'
            return b,'B'
        return a,'A'
