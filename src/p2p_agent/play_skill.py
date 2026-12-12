"""Lawful visual state, temporal sensor memory, target progression and Play reward."""
from collections import deque
from dataclasses import dataclass
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from .kinematics import Kinematics
from .cartesian import CartesianAdapter
from .vision import three_view_calibration
from .play_vision import estimate_object
from .tactile_fk import FINGERS

TACTILE_KEYS=['force_w_N','force_local_N','position_base_m','rotation_base','time_s']
HISTORY=24 # 0.2 seconds = both complete consecutive 10 Hz intervals, including all 12 new samples
TIPS=['left_index_fingertip','left_middle_fingertip','left_ring_fingertip','left_thumb_fingertip','left_pinky_fingertip']
CORNERS=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)

def blank_history():
    return {'force_w_N':np.zeros((HISTORY,5,3),np.float32),'force_local_N':np.zeros((HISTORY,5,3),np.float32),
            'position_base_m':np.zeros((HISTORY,5,3),np.float32),'rotation_base':np.tile(np.eye(3,dtype=np.float32),(HISTORY,5,1,1)),
            'time_s':np.zeros(HISTORY,np.float64),'valid':np.zeros((HISTORY,5),bool)}

class SkillState:
    def __init__(self,spec,calibration,rng):
        self.spec=spec;self.calibration=calibration;self.kin=Kinematics(spec);self.limits=np.asarray(spec['joint_limits_rad']);self.rng=rng
        self.reset()
    def reset(self):
        self.history=blank_history();self.last_sample_time=-np.inf;self.last_frame=None;self.tick=0;self.valid=False;self.fresh=False;self.age=999
        self.center=np.zeros(3);self.rotation=np.eye(3);self.size=np.ones(3)*.03;self.confidence=0.;self.orientation_confidence=0.
        self.last_action=np.zeros(29);self.goal=np.array([0.,0.,.65]);self.goal_rot=np.eye(3);self.goal_id=0
        self.z0=None;self.zlow0=None;self.low=0.;self.last_reward_time=None;self.initial_size=None;self.lift=0.;self.now_hold=False;self.ever_lift=False;self.best_lift=0.;self.window=deque(maxlen=6)
        self.wrist_velocity=np.zeros(3);self.wrist_omega=np.zeros(3);self.q=np.zeros(29);self.qvel=np.zeros(29);self.fk=self.kin.fk(self.q);self.wrist=self.fk['iiwa14_link_7'];self.distances=np.ones(5)
        self.best_dist=None;self.best_error=None;self.goal_steps=0;self.drop_reported=False;self.held_last=False;self.hold_lost_time=0.
        self.events={};self.trace={};self.total_samples=0;self.contact_onsets=0;self.cloud=None;self.previous_time=None;self.current_time=0.
    def observe(self,packet,index,vision=True):
        old_wrist=self.wrist.copy();old_time=self.current_time
        self.q=packet['qpos'][index].astype(float).copy();self.qvel=packet['qvel'][index].astype(float).copy();self.fk=self.kin.fk(self.q);self.wrist=self.fk['iiwa14_link_7']
        self.previous_time=self.current_time;self.current_time=float(packet['time_s'][index]);elapsed=max(self.current_time-old_time,1/120)
        self.wrist_velocity=(self.wrist[:3,3]-old_wrist[:3,3])/elapsed;self.wrist_omega=Rotation.from_matrix(self.wrist[:3,:3]@old_wrist[:3,:3].T).as_rotvec()/elapsed
        t=packet['tactile'];new_samples=0
        for j in range(2):
            stamp=float(t['time_s'][index,j])
            if stamp<=self.last_sample_time:continue
            prior=np.linalg.norm(self.history['force_w_N'][-1],axis=-1)>.1
            for k in TACTILE_KEYS+['valid']:
                self.history[k][:-1]=self.history[k][1:];self.history[k][-1]=t[k][index,j]
            current=(np.linalg.norm(t['force_w_N'][index,j],axis=-1)>.1)&t['valid'][index,j]
            self.contact_onsets+=int((current&~prior).sum());self.last_sample_time=stamp;new_samples+=1
        self.total_samples+=new_samples;self.fresh=False;self.age+=1
        key=tuple(packet['camera_frame'][index].tolist())
        if vision and key!=self.last_frame:
            self.last_frame=key;cal=three_view_calibration(self.calibration,self.spec,self.fk)
            e,blobs=estimate_object(packet['rgb'][index],cal,self.fk)
            self.trace['red_valid_views']=[False if b is None else b['red_valid'] for b in blobs]
            okay=e is not None and e['confidence']>.35 and (e['pair']==[0,1] or e['pair_disagreement_m']<.07)
            if okay and self.age<30 and self.cloud is not None:
                okay=np.linalg.norm(e['center']-self.center)<.045+min(self.age,12)*.002
                okay=okay and .5<np.prod(np.maximum(e['size'],.01))/np.prod(np.maximum(self.size,.01))<2.0
            if okay:
                rot=e['rotation'];scores=[]
                for signs in [[1,1,1],[-1,-1,1],[-1,1,-1],[1,-1,-1]]:
                    rr=rot@np.diag(signs);scores.append((np.linalg.norm(rr-self.rotation),rr))
                self.rotation=min(scores,key=lambda x:x[0])[1] if self.cloud is not None else rot
                self.center=e['center'];self.size=e['size'];self.cloud=e['cloud'];self.low=e['z_low'];self.confidence=e['confidence'];self.orientation_confidence=e['orientation_confidence']
                self.valid=self.fresh=True;self.age=0
                local=self.wrist[:3,:3].T@(self.center-self.wrist[:3,3]);self.window.append((self.current_time,self.center.copy(),self.wrist[:3,3].copy(),local))
            else:self.valid=False;self.confidence=0.;self.window.clear()
        if self.age>12:self.valid=False;self.now_hold=False
        if self.valid and self.cloud is not None:
            tips=np.array([self.fk[n][:3,3] for n in TIPS]);self.distances=np.sqrt(((self.cloud[:,None]-tips[None])**2).sum(-1)).min(0)
        self.lift=0. if self.z0 is None else min(self.center[2]-self.z0,self.low-self.zlow0)
        self.update_hold()
        self.trace.update(valid=self.valid,fresh=self.fresh,age_steps=self.age,confidence=self.confidence,center=self.center.tolist(),size=self.size.tolist(),lift_m=self.lift,now_hold=self.now_hold,ever_lift=self.ever_lift,
            opposed_load=self.opposed_load,contact_fingers=int(self.contacts.sum()),tactile_samples_total=self.total_samples,tactile_new_samples=new_samples,near_min_m=float(self.distances.min()),goal_id=self.goal_id,goal=self.goal.tolist(),goal_error_m=self.goal_error())
        self.tick+=1
    @property
    def contacts(self):return (np.linalg.norm(self.history['force_w_N'][-1],axis=-1)>.1)&self.history['valid'][-1]
    @property
    def opposed_load(self):
        force=self.history['force_w_N'][-1];norm=np.linalg.norm(force,axis=-1)
        unit=force/np.maximum(norm[:,None],1e-8);dot=unit@unit.T
        valid=self.contacts;dot[~(valid[:,None]&valid[None,:])]=1.;np.fill_diagonal(dot,1.)
        return bool(dot.min()<-.2)
    def update_hold(self):
        window=list(self.window);stable=False
        if self.valid and len(window)>=3 and window[-1][0]-window[-3][0]>=.15:
            local=np.array([r[3] for r in window[-3:]]);stable=np.max(np.std(local,axis=0))<.012
        self.now_hold=bool(self.valid and self.age<=6 and self.lift>.018 and self.opposed_load and self.contacts.sum()>=2 and stable and self.distances.min()<.04)
    def begin(self):
        """Reset progress baselines at a legal, actually executed local start."""
        if self.valid:
            self.z0=float(self.center[2]);self.zlow0=float(self.low);self.initial_size=self.size.copy();self.best_dist=self.distances.copy()
            self.goal=self.center+np.array([0.,0.,.065]);self.goal_rot=self.rotation.copy()
            self.new_goal();self.goal_id=0;self.best_error=self.goal_error()
            if hasattr(self,'trace'):self.trace.update(goal_id=0,goal=self.goal.tolist(),goal_rotation=self.goal_rot.tolist(),goal_error_m=self.best_error)
        self.best_lift=0.;self.ever_lift=False;self.now_hold=False;self.goal_steps=0
    def goal_error(self):
        offsets=CORNERS*(np.maximum(self.size,.012)*.5)
        obj=self.center+offsets@self.rotation.T;target=self.goal+offsets@self.goal_rot.T
        return float(np.linalg.norm(target-obj,axis=-1).max())
    def new_goal(self):
        # Bounds can otherwise turn a downward sample into the current pose,
        # awarding repeated goals without any motion. Reject already-near goals.
        for _ in range(32):
            delta=self.rng.normal(size=3);delta/=max(np.linalg.norm(delta),1e-8);distance=self.rng.uniform(.03,.07)
            self.goal=self.center+delta*distance;self.goal[2]=max(self.goal[2],float(self.z0)+.04)
            self.goal[:2]=np.clip(self.goal[:2],[-.2,-.14],[.2,.14])
            axis=self.rng.normal(size=3);axis/=max(np.linalg.norm(axis),1e-8)
            self.goal_rot=Rotation.from_rotvec(axis*self.rng.uniform(.15,.5)).as_matrix()@self.rotation
            if self.goal_error()>.035:break
        else:
            self.goal=self.center+np.array([-.05 if self.center[0]>0 else .05,0.,.03])
        self.goal_id+=1;self.best_error=self.goal_error();self.goal_steps=0
        if hasattr(self,'trace'):self.trace.update(goal_id=self.goal_id,goal=self.goal.tolist(),goal_rotation=self.goal_rot.tolist(),goal_error_m=self.best_error)
        # Tactile/history/lift latch are deliberately retained across goals.
    def features(self):
        wrist=self.wrist;local=wrist[:3,:3].T@(self.center-wrist[:3,3]);goal_rel=wrist[:3,:3].T@(self.goal-wrist[:3,3])
        offsets=CORNERS*np.maximum(self.size,.012)*.5
        kp=((self.goal+offsets@self.goal_rot.T)-(self.center+offsets@self.rotation.T))@wrist[:3,:3]
        f=np.r_[np.clip(2*(self.q-self.limits[:,0])/np.diff(self.limits,axis=1)[:,0]-1,-2,2),np.clip(self.qvel/5,-3,3),self.last_action,
                local*5,(wrist[:3,:3].T@self.rotation)[:,:2].T.ravel(),self.size*5,kp.ravel()*5,self.distances*5,
                self.confidence,min(self.age/60,2),float(self.valid),goal_rel*5,(wrist[:3,:3].T@self.goal_rot)[:,:2].T.ravel(),self.lift*5,float(self.now_hold)]
        return np.clip(f,-5,5).astype(np.float32)
    def reward(self,dt):
        terms={'fingertip_progress':0.,'early_lift':0.,'first_lift':0.,'hold':0.,'goal_progress':0.,'goal_bonus':0.,'drop':0.,
               'joint_velocity':-dt*(.003*np.abs(self.qvel[:7]).sum()+.0003*np.abs(self.qvel[7:]).sum()),
               'excess_force':-dt*.01*np.maximum(np.linalg.norm(self.history['force_w_N'][-1],axis=-1)-8.,0).sum()}
        if self.last_reward_time==self.current_time:return {k:0. for k in terms}
        self.last_reward_time=self.current_time
        if self.z0 is None:
            if self.fresh and self.valid:self.begin()
            return terms
        if self.valid and self.fresh:
            if self.best_dist is None:self.best_dist=self.distances.copy()
            if not self.now_hold:
                terms['fingertip_progress']=12.*float(np.maximum(self.best_dist-self.distances,0).sum())
                self.best_dist=np.minimum(self.best_dist,self.distances)
            early=False
            if len(self.window)>=2:
                a,b=list(self.window)[-2:];dz=b[1][2]-a[1][2];wz=b[2][2]-a[2][2]
                early=bool(self.opposed_load and self.contacts.sum()>=2 and dz>.001 and wz>.0005 and np.linalg.norm(b[3]-a[3])<.02 and self.distances.min()<.04)
            if early:
                progress=max(0.,min(self.lift,.12)-max(self.best_lift,.008));terms['early_lift']=40.*progress;self.best_lift=max(self.best_lift,self.lift)
                if self.lift>.04 and not self.ever_lift:terms['first_lift']=3.;self.ever_lift=True
            if self.now_hold:
                self.held_last=True;self.hold_lost_time=0.
                # Paid on new measured intervals, not on cached 60Hz rereads.
                span=min(.1,max(0.,self.window[-1][0]-self.window[-2][0])) if len(self.window)>1 else 0.
                terms['hold']=.3*span
                error=self.goal_error()
                if self.best_error is None:self.best_error=error
                terms['goal_progress']=20.*max(0.,self.best_error-error);self.best_error=min(self.best_error,error)
                self.goal_steps=self.goal_steps+1 if error<.025 and self.orientation_confidence>.2 else 0
                if self.goal_steps>=3:terms['goal_bonus']=3.;self.new_goal()
            else:self.goal_steps=0
        if self.held_last and not self.now_hold:
            self.hold_lost_time+=dt
            if self.hold_lost_time>.3 and not self.drop_reported:terms['drop']=-2.;self.drop_reported=True
        for k,v in terms.items():
            if v>0:self.events[k]=self.events.get(k,0)+1
        return {k:float(v) for k,v in terms.items()}

class TargetAdapter(CartesianAdapter):
    """Actor chooses an object-frame 6D grip target and absolute hand synergies.

    No task action is added as a residual. IK is a generic target servo.
    """
    def __init__(self,kin,limits):super().__init__(kin,limits,synergy=True)
    def target(self,z,state):
        axis=state.rotation[:,0];yaw=np.arctan2(axis[1],axis[0])
        basis=Rotation.from_euler('z',yaw).as_matrix();base=basis@Rotation.from_euler('x',np.pi/2).as_matrix()
        rotation=Rotation.from_rotvec(np.asarray(z[3:6])*.7).as_matrix()@base
        center=state.center if state.valid else state.wrist[:3,3]+state.wrist[:3,:3]@np.array([0.,-.08,.235])
        grip=center+basis@(np.asarray(z[:3])*np.array([.10,.10,.06]))
        # Resolve the commanded pad barycenter from public FK and the actor's
        # absolute hand targets. A fixed virtual palm offset misrepresented the
        # open/curled geometry and left all pads several cm above the object.
        desired_q=state.q.copy();hand=self.decode_hand(z)
        desired_q[7:]=self.limits[7:,0]+.5*(hand+1)*np.diff(self.limits[7:],axis=1)[:,0]
        frames=self.kin.fk(desired_q);ref=frames['iiwa14_link_7']
        pads=np.array([frames[n][:3,3] for n in ['left_thumb_fingertip','left_index_fingertip','left_middle_fingertip']]).mean(0)
        local=ref[:3,:3].T@(pads-ref[:3,3])
        wrist=grip-rotation@local
        return wrist,rotation
    def command_state(self,z,state):
        target,rot=self.target(z,state);w=state.wrist
        velocity=np.r_[(target-w[:3,3])*3.,Rotation.from_matrix(rot@w[:3,:3].T).as_rotvec()*2.]
        physical=np.r_[np.clip(velocity/self.scale,-1,1),z[6:]]
        return super().command(physical,state.q)
    def prefix(self,state):
        z=np.zeros(12);z[2]=.5;z[6]=-.5;z[7:]=-1.
        return self.command_state(z,state)
