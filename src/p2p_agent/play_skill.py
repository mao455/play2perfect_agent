"""Lawful visual state, temporal sensor memory, target progression and Play reward."""
from collections import deque
from dataclasses import dataclass
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from .kinematics import Kinematics
from .cartesian import CartesianAdapter,tracking_limited_velocity
from .vision import three_view_calibration
from .play_vision import estimate_object
from .tactile_fk import FINGERS

TACTILE_KEYS=['force_w_N','force_local_N','position_base_m','rotation_base','time_s']
HISTORY=24 # 0.2 seconds at 120 Hz; exactly two new samples per policy tick
TIPS=['left_index_fingertip','left_middle_fingertip','left_ring_fingertip','left_thumb_fingertip','left_pinky_fingertip']
CORNERS=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)

def blank_history():
    return {'force_w_N':np.zeros((HISTORY,5,3),np.float32),'force_local_N':np.zeros((HISTORY,5,3),np.float32),
            'position_base_m':np.zeros((HISTORY,5,3),np.float32),'rotation_base':np.tile(np.eye(3,dtype=np.float32),(HISTORY,5,1,1)),
            'time_s':np.zeros(HISTORY,np.float64),'valid':np.zeros((HISTORY,5),bool)}

def loaded_relative_motion(history,window):
    """Observed motion during a loaded trial lift, never contact identity.

    Both endpoints must have arrived, synchronized normal-force evidence.
    A new RGB interval contributes once; rigid object/hand motion costs zero.
    """
    if len(window)<2:return 0.
    a,b=list(window)[-2:]
    if b[0]<=a[0] or b[2][2]-a[2][2]<=.0005:return 0.
    for stamp in (a[0],b[0]):
        j=int(np.argmin(abs(history['time_s']-stamp)))
        if abs(history['time_s'][j]-stamp)>1/120+1e-8:return 0.
        force=history['force_w_N'][j];norm=np.linalg.norm(force,axis=-1)
        contacts=(norm>.1)&history['valid'][j]
        unit=force/np.maximum(norm[:,None],1e-8);dot=unit@unit.T
        dot[~(contacts[:,None]&contacts[None,:])]=1.;np.fill_diagonal(dot,1.)
        if contacts.sum()<2 or dot.min()>=-.2:return 0.
    return max(0.,float(np.linalg.norm(b[3]-a[3]))-.008)

class SkillState:
    def __init__(self,spec,calibration,rng):
        self.spec=spec;self.calibration=calibration;self.kin=Kinematics(spec);self.limits=np.asarray(spec['joint_limits_rad']);self.rng=rng
        self.reset()
    def reset(self):
        self.history=blank_history();self.last_sample_time=-np.inf;self.last_frame=None;self.tick=0;self.valid=False;self.fresh=False;self.age=999;self.visual_time=-np.inf
        self.center=np.zeros(3);self.rotation=np.eye(3);self.size=np.ones(3)*.03;self.confidence=0.;self.orientation_confidence=0.
        self.last_action=np.zeros(29);self.goal=np.array([0.,0.,.65]);self.goal_rot=np.eye(3);self.goal_id=0
        self.policy_intent=None;self.policy_intent_goal=None;self.holding_goal_active=False;self.short_goal=None;self.short_condition=np.zeros(6);self.short_goal_id=0;self.short_update_time=None;self.previous_q=None;self.previous_tips=None
        self.rest_reference=None;self.reference_credible=False;self.settle_window=deque(maxlen=4);self.geometry_reason="no_measurement"
        self.z0=None;self.zlow0=None;self.low=0.;self.last_reward_time=None;self.initial_size=None;self.lift=0.;self.now_hold=False;self.ever_lift=False;self.best_lift=0.;self.window=deque(maxlen=6)
        self.wrist_velocity=np.zeros(3);self.wrist_omega=np.zeros(3);self.q=np.zeros(29);self.qvel=np.zeros(29);self.fk=self.kin.fk(self.q);self.wrist=self.fk['iiwa14_link_7'];self.distances=np.ones(5)
        self.best_dist=None;self.best_error=None;self.goal_steps=0;self.drop_reported=False;self.held_last=False;self.hold_lost_time=0.
        self.events={};self.trace={};self.total_samples=0;self.contact_onsets=0;self.cloud=None;self.previous_time=None;self.current_time=0.
    def observe(self,packet,index,vision=True,visual_result=None):
        old_wrist=self.wrist.copy();old_time=self.current_time;self.previous_q=self.q.copy();self.previous_tips=np.array([self.fk[k][:3,3] for k in TIPS]);self.generation=int(packet['generation'][index])
        self.q=packet['qpos'][index].astype(float).copy();self.joint_targets=packet.get('joint_targets_rad',packet['qpos'])[index].astype(float).copy();self.qvel=packet['qvel'][index].astype(float).copy();self.fk=self.kin.fk(self.q);self.wrist=self.fk['iiwa14_link_7']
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
        if visual_result is not None or (vision and key!=self.last_frame):
            capture_time=float(packet.get('camera_time_s',packet['time_s'])[index]);capture_fk=self.kin.fk(packet.get('camera_qpos',packet['qpos'])[index]);capture_wrist=capture_fk['iiwa14_link_7']
            if visual_result is None:
                cal=three_view_calibration(self.calibration,self.spec,capture_fk);e,blobs=estimate_object(packet['rgb'][index],cal,capture_fk)
            else:
                e,blobs=visual_result['estimate'],visual_result['blobs'];capture_time=visual_result['time_s'];key=visual_result['frame'];capture_wrist=visual_result['wrist']
            self.last_frame=key
            self.trace['red_valid_views']=[False if b is None else b['red_valid'] for b in blobs]
            self.trace['visual_clipped_views']=[None if b is None else bool(b['clipped']) for b in blobs]
            self.trace['visual_pair']=None if e is None else e['pair']
            self.trace['visual_candidate_time_s']=capture_time
            okay=capture_time>self.visual_time and self.current_time-capture_time<=.2 and e is not None and e['confidence']>.35 and (e['pair']==[0,1] or e['pair_disagreement_m']<.07)
            self.geometry_reason='new_geometry' if okay else 'missing_or_stale_geometry'
            if e is None and sum(b is not None and b['clipped'] for b in blobs)>=2:self.geometry_reason='insufficient_unclipped_views'
            if okay and self.initial_size is not None:
                length_ratio=float(e['size'][0]/max(self.initial_size[0],1e-6))
                volume_ratio=float(np.prod(np.maximum(e['size'],.01))/np.prod(np.maximum(self.initial_size,.01)))
                if not (.7<length_ratio<1.4 and .4<volume_ratio<2.5):okay=False;self.geometry_reason='incomplete_contour_vs_settled_reference'
                self.trace['shape_ratio_to_reference']=[length_ratio,volume_ratio]
            if okay and self.age<30 and self.cloud is not None:
                if np.linalg.norm(e['center']-self.center)>=.045+min(self.age,12)*.002:
                    okay=False;self.geometry_reason='discontinuous_visual_center'
                elif not .5<np.prod(np.maximum(e['size'],.01))/np.prod(np.maximum(self.size,.01))<2.0:
                    okay=False;self.geometry_reason='discontinuous_visual_volume'
            if okay:
                rot=e['rotation'];scores=[]
                for signs in [[1,1,1],[-1,-1,1],[-1,1,-1],[1,-1,-1]]:
                    rr=rot@np.diag(signs);scores.append((np.linalg.norm(rr-self.rotation),rr))
                self.rotation=min(scores,key=lambda x:x[0])[1] if self.cloud is not None else rot
                self.center=e['center'];self.size=e['size'];self.cloud=e['cloud'];self.low=e['z_low'];self.confidence=e['confidence'];self.orientation_confidence=e['orientation_confidence']
                self.valid=self.fresh=True;self.visual_time=capture_time;self.age=max(0,round((self.current_time-capture_time)*60))
                local=capture_wrist[:3,:3].T@(self.center-capture_wrist[:3,3]);self.window.append((capture_time,self.center.copy(),capture_wrist[:3,3].copy(),local))
            else:self.valid=False;self.confidence=0.;self.window.clear()
        if self.age>12:self.valid=False;self.now_hold=False
        if self.valid and self.cloud is not None:
            tips=np.array([self.fk[n][:3,3] for n in TIPS]);self.distances=np.sqrt(((self.cloud[:,None]-tips[None])**2).sum(-1)).min(0)
        if self.fresh and self.valid and self.rest_reference is None and not self.contacts.any() and self.distances.min()>.07:
            self.settle_window.append((self.visual_time,self.center.copy(),self.low,self.size.copy()))
            if len(self.settle_window)>=3 and self.settle_window[-1][0]-self.settle_window[0][0]>=.15:
                c=np.array([x[1] for x in self.settle_window]);low=np.array([x[2] for x in self.settle_window])
                if np.max(np.std(c,axis=0))<.004 and np.std(low)<.004:
                    self.rest_reference=dict(time_s=self.visual_time,center=np.median(c,axis=0),low=float(np.median(low)),size=np.median([x[3] for x in self.settle_window],axis=0))
        self.lift=0. if self.z0 is None else min(self.center[2]-self.z0,self.low-self.zlow0)
        self.update_hold()
        self.trace.update(reference_credible=self.reference_credible,geometry_reason=self.geometry_reason,visual_source_frame=self.last_frame,visual_time_s=self.visual_time,visual_age_s=self.current_time-self.visual_time,reference_center_z_m=self.z0,reference_low_z_m=self.zlow0,valid=self.valid,fresh=self.fresh,age_steps=self.age,confidence=self.confidence,center=self.center.tolist(),size=self.size.tolist(),lift_m=self.lift,now_hold=self.now_hold,ever_lift=self.ever_lift,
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
        self.now_hold=bool(getattr(self,'reference_credible',True) and self.valid and self.age<=6 and self.lift>.018 and self.opposed_load and self.contacts.sum()>=2 and stable and self.distances.min()<.04)
    def begin(self):
        """Reset progress baselines at a legal, actually executed local start."""
        if self.valid:
            reference=getattr(self,'rest_reference',None)
            self.reference_credible=reference is not None or not hasattr(self,'rest_reference')
            self.z0=float(self.center[2]) if reference is None else float(reference['center'][2]);self.zlow0=float(self.low) if reference is None else reference['low'];self.initial_size=self.size.copy() if reference is None else reference['size'].copy();self.best_dist=self.distances.copy()
            self.goal=self.center+np.array([0.,0.,.065]);self.goal_rot=self.rotation.copy()
            self.new_goal();self.goal_id=0;self.best_error=self.goal_error()
            if hasattr(self,'trace'):self.trace.update(goal_id=0,goal=self.goal.tolist(),goal_rotation=self.goal_rot.tolist(),goal_error_m=self.best_error)
        self.lift=0. if self.z0 is None else min(self.center[2]-self.z0,self.low-self.zlow0)
        self.best_lift=max(0.,self.lift);self.ever_lift=False;self.now_hold=False;self.goal_steps=0
    def advance_short_goal(self):
        """External state goals, never commands: policy remains free every tick.

        Condition and goal are part of features(), so PPO sees exactly the same
        condition as collection. Changes of a target alone never earn shaping.
        """
        if self.short_update_time==self.current_time:return
        self.short_update_time=self.current_time
        # A cached RGB age crossing is not a release event. Only a new
        # measured held state enters this goal context; it persists until an
        # observed drop/reset, without changing success or reward predicates.
        if self.fresh and self.now_hold:self.holding_goal_active=True
        if self.drop_reported:self.holding_goal_active=False
        held_context=(self.holding_goal_active or self.ever_lift) and not self.drop_reported
        self.trace['holding_goal_active']=bool(held_context)
        if held_context:
            if self.short_goal is not None:self.short_goal=None;self.short_condition[:]=0.;self.new_goal()
            return
        near=self.valid and self.distances.min()<.05
        if self.short_goal is None or self.current_time>=self.short_goal['end']:
            self.short_goal=None;self.short_condition[:]=0.
            if not near:return
            tips=np.array([self.fk[k][:3,3] for k in TIPS]);axis=tips[3]-(tips[0]+tips[1])/2;axis/=max(np.linalg.norm(axis),1e-8)
            projected=(self.cloud-self.center)@axis
            width=float(np.quantile(projected,.9)-np.quantile(projected,.1))
            duration=float(self.rng.uniform(.4,.6));overlap=float(self.rng.uniform(.3,.6))
            self.short_goal=dict(id=self.short_goal_id,start=self.current_time,end=self.current_time+duration,aperture=float(np.clip(width*self.rng.uniform(.8,1.),.015,.08)),opposition=float(self.rng.uniform(.45,1.15)),trial_dz=float(self.rng.uniform(.005,.015)),xy=self.rng.uniform(-.008,.008,2),origin=self.center.copy(),rotation=self.rotation.copy(),overlap=overlap)
            self.short_goal_id+=1
        g=self.short_goal;t=np.clip((self.current_time-g['start'])/(g['end']-g['start']),0,1);lift_phase=np.clip((t-g['overlap'])/(1-g['overlap']),0,1)
        self.goal=g['origin']+np.r_[g['xy']*t,g['trial_dz']*lift_phase];self.goal_rot=g['rotation'].copy()
        self.short_condition=np.array([g['aperture']/.08,g['opposition']/1.2,g['trial_dz']/.02,t,1.-t,1.])
        self.trace.update(short_goal_id=g['id'],short_condition=self.short_condition.tolist(),short_goal_aperture_m=g['aperture'],short_goal_opposition_rad=g['opposition'],short_goal_trial_dz_m=g['trial_dz'],short_goal_start_s=g['start'],short_goal_end_s=g['end'])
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
                self.confidence,min(self.age/60,2),float(self.valid),goal_rel*5,(wrist[:3,:3].T@self.goal_rot)[:,:2].T.ravel(),self.lift*5,float(self.now_hold),self.short_condition]
        return np.clip(f,-5,5).astype(np.float32)
    def reward(self,dt):
        terms={'fingertip_progress':0.,'early_lift':0.,'first_lift':0.,'hold':0.,'goal_progress':0.,'goal_bonus':0.,'drop':0.,
               'short_goal_progress':0.,'short_grip_alignment':0.,'loaded_relative_motion':0.,'joint_velocity':-dt*(.003*np.abs(self.qvel[:7]).sum()+.0003*np.abs(self.qvel[7:]).sum()),
               'excess_force':-dt*.01*np.maximum(np.linalg.norm(self.history['force_w_N'][-1],axis=-1)-8.,0).sum()}
        if self.last_reward_time==self.current_time:return {k:0. for k in terms}
        self.last_reward_time=self.current_time
        if getattr(self,'short_goal',None) is not None and self.previous_tips is not None and self.valid:
            tips=np.array([self.fk[k][:3,3] for k in TIPS]);thumb=tips[3];opponent=(tips[0]+tips[1])/2
            if not self.opposed_load and self.distances.min()<.05:
                before=self.previous_tips[[3,0,1]].mean(0);after=tips[[3,0,1]].mean(0)
                terms['short_grip_alignment']=10.*(np.linalg.norm(before-self.center)-np.linalg.norm(after-self.center))
            sides=np.dot(thumb-self.center,opponent-self.center)<0 and self.distances[3]<.04 and min(self.distances[:2])<.04
            if sides:
                aperture=np.linalg.norm(thumb-opponent);old_aperture=np.linalg.norm(self.previous_tips[3]-(self.previous_tips[0]+self.previous_tips[1])/2);goal=self.short_goal
                terms['short_goal_progress']=10.*(abs(old_aperture-goal['aperture'])-abs(aperture-goal['aperture']))+.05*(abs(self.previous_q[7]-goal['opposition'])-abs(self.q[7]-goal['opposition']))
        if self.z0 is None:
            if self.fresh and self.valid:self.begin()
            return terms
        if self.valid and self.fresh:
            tips=np.array([self.fk[k][:3,3] for k in TIPS]) if hasattr(self,'fk') else None
            if tips is not None:
                thumb=tips[3];opponent=(tips[0]+tips[1])/2
                sides=np.dot(thumb-self.center,opponent-self.center)<0 and self.distances[3]<.04 and min(self.distances[:2])<.04
                if sides:
                    motion=loaded_relative_motion(self.history,self.window)
                    terms['loaded_relative_motion']=-10.*motion
                    self.trace['loaded_relative_motion_m']=motion
            if self.best_dist is None:self.best_dist=self.distances.copy()
            if not self.now_hold:
                terms['fingertip_progress']=12.*float(np.maximum(self.best_dist-self.distances,0).sum())
                self.best_dist=np.minimum(self.best_dist,self.distances)
            early=False
            if len(self.window)>=2:
                a,b=list(self.window)[-2:];dz=b[1][2]-a[1][2];wz=b[2][2]-a[2][2]
                sample=-1
                if hasattr(self,'visual_time'):
                    sample=int(np.argmin(abs(self.history['time_s']-self.visual_time)))
                force=self.history['force_w_N'][sample];valid=self.history['valid'][sample];norm=np.linalg.norm(force,axis=-1);contact=(norm>.1)&valid;unit=force/np.maximum(norm[:,None],1e-8);dot=unit@unit.T;dot[~(contact[:,None]&contact[None,:])]=1.;np.fill_diagonal(dot,1.)
                aligned=not hasattr(self,'visual_time') or abs(self.history['time_s'][sample]-self.visual_time)<1/120+1e-8
                early=bool(getattr(self,'reference_credible',True) and aligned and dot.min()<-.2 and contact.sum()>=2 and dz>.001 and wz>.0005 and np.linalg.norm(b[3]-a[3])<.02 and self.distances.min()<.04)
            if early:
                crossed=self.best_lift<=.04<self.lift
                progress=max(0.,min(self.lift,.12)-max(self.best_lift,.008));terms['early_lift']=40.*progress;self.best_lift=max(self.best_lift,self.lift)
                if crossed and not self.ever_lift:terms['first_lift']=3.;self.ever_lift=True
            if self.now_hold:
                self.held_last=True;self.hold_lost_time=0.
                # Paid on new measured intervals, not on cached 60Hz rereads.
                span=min(.1,max(0.,self.window[-1][0]-self.window[-2][0])) if len(self.window)>1 else 0.
                terms['hold']=.3*span
                # The close-range condition moves its own target every tick.
                # It cannot earn transport progress against a previous 6D goal.
                # advance_short_goal installs a fixed held goal after this tick,
                # and new_goal anchors its error at that actual measured pose.
                if getattr(self,'short_goal',None) is None:
                    error=self.goal_error()
                    if self.best_error is None:self.best_error=error
                    terms['goal_progress']=20.*max(0.,self.best_error-error);self.best_error=min(self.best_error,error)
                    self.goal_steps=self.goal_steps+1 if error<.025 and self.orientation_confidence>.2 else 0
                    if self.goal_steps>=3:terms['goal_bonus']=3.;self.new_goal()
                else:self.goal_steps=0
            else:self.goal_steps=0
        if self.held_last and not self.now_hold:
            # Occlusion is unknown, not a demonstrated dropped object. Require
            # visible return to the settled support height before a drop penalty.
            if self.valid and self.lift<.008:
                self.hold_lost_time+=dt
                if self.hold_lost_time>.3 and not self.drop_reported:terms['drop']=-2.;self.drop_reported=True
            else:self.hold_lost_time=0.
        for k,v in terms.items():
            if v>0:self.events[k]=self.events.get(k,0)+1
        return {k:float(v) for k,v in terms.items()}

class TargetAdapter(CartesianAdapter):
    """Actor chooses an object-frame 6D grip target and absolute hand synergies.

    No task action is added as a residual. IK is a generic target servo.
    """
    def __init__(self,kin,limits):
        super().__init__(kin,limits,synergy=True);self.solver_method='bvls'
        neutral=np.zeros(len(limits));z=np.zeros(12);neutral[7:]=self.limits[7:,0]+.5*(self.decode_hand(z)+1)*np.diff(self.limits[7:],axis=1)[:,0]
        frames=self.kin.fk(neutral);w=frames['iiwa14_link_7'];span=frames[TIPS[3]][:3,3]-(frames[TIPS[0]][:3,3]+frames[TIPS[1]][:3,3])/2
        projected=Rotation.from_euler('x',np.pi/2).as_matrix()@w[:3,:3].T@span
        self.grip_yaw_offset=np.pi/2-np.arctan2(projected[1],projected[0])
    def target(self,z,state):
        axis=state.rotation[:,0]
        if np.linalg.norm(axis[:2])<.2:axis=state.rotation[:,1]
        yaw=np.arctan2(axis[1],axis[0])
        basis=Rotation.from_euler('z',yaw).as_matrix();base=basis@Rotation.from_euler('z',self.grip_yaw_offset).as_matrix()@Rotation.from_euler('x',np.pi/2).as_matrix()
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
        command=super().command(physical,state.q)
        if hasattr(state,'joint_targets'):
            drift=state.joint_targets[:7]-state.q[:7]
            state.trace.update(arm_target_tracking_error_max_rad=float(np.max(abs(drift))),arm_antiwindup_active=bool(np.any(abs(drift)>.04)))
            command[:7]=tracking_limited_velocity(command[:7]*.15,state.q[:7],state.joint_targets[:7])/.15
        return command
    def prefix_ready(self,state):
        if not state.valid or state.age>6:return False
        z=np.zeros(12);z[2]=.5;z[6]=-.5;z[7:]=-1.
        target,rotation=self.target(z,state)
        position_error=float(np.linalg.norm(target-state.wrist[:3,3]))
        orientation_error=float(np.linalg.norm(Rotation.from_matrix(rotation@state.wrist[:3,:3].T).as_rotvec()))
        state.trace.update(prefix_position_error_m=position_error,prefix_orientation_error_rad=orientation_error)
        return position_error<.045 and orientation_error<.4 and state.distances.min()<.05
    def prefix(self,state):
        z=np.zeros(12);z[2]=.5;z[6]=-.5;z[7:]=-1.
        return self.command_state(z,state)
