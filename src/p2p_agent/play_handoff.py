"""Same-observation independent multi-step learned rollouts and feedback handoff.

No simulator handle or state-clone API is accepted here. Dynamics is fitted only
to lawful executed sensor transitions; the rollout is explicitly predictive.
"""
import copy,time,hashlib
from collections import deque,Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
from .play_skill import TACTILE_KEYS,FINGERS
from .play_learning import snapshot,tensors


def force_log(f):return np.sign(f)*np.log1p(np.abs(f))

def vector(s):
    return np.r_[s.q,s.qvel/5,s.center*5,Rotation.from_matrix(s.rotation).as_rotvec(),force_log(s.history['force_w_N'][-1]).ravel()].astype(np.float32)

class ObservedDynamics(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Linear(n+12+15,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,79))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.buffer=deque(maxlen=16000);self.transitions=0;self.fit_steps=0;self.error_ema=np.ones(4);self.ready=False;self.object_error_window=deque(maxlen=100)
        self.optimizer=torch.optim.Adam(self.parameters(),lr=3e-4)
    def record(self,before,z,after,store=True):
        inp=np.r_[before.features(),z,force_log(before.history['force_w_N'][-1]).ravel()].astype(np.float32);target=vector(after)-vector(before)
        mask=np.ones(79,np.float32)
        if not(before.valid and after.valid):mask[58:64]=0
        with torch.no_grad():error=np.abs(self.net(torch.tensor(inp)[None])[0].numpy()-target)*mask
        errors=np.array([error[:29].mean(),error[29:58].mean(),error[58:61].mean()/5,error[64:].mean()])
        self.error_ema[[0,1,3]]=.99*self.error_ema[[0,1,3]]+.01*errors[[0,1,3]]
        if before.valid and after.valid:
            self.error_ema[2]=.99*self.error_ema[2]+.01*errors[2]
            self.object_error_window.append(float(errors[2]))
        if store:self.buffer.append((inp,target,mask))
        self.transitions+=1;self.refresh_ready()
    def refresh_ready(self):
        self.ready=bool(self.transitions>=512 and len(self.object_error_window)>=64
            and np.quantile(self.object_error_window,.9)<.02 and self.error_ema[0]<.04 and self.error_ema[3]<.3)
    def fit(self,rng):
        if len(self.buffer)<64:return None
        ids=rng.choice(len(self.buffer),min(256,len(self.buffer)),replace=False);xs,ys,ms=zip(*(self.buffer[i] for i in ids));x=torch.tensor(np.stack(xs));y=torch.tensor(np.stack(ys));m=torch.tensor(np.stack(ms))
        with torch.no_grad():err=(self.net(x)-y).abs()*m
        errors=np.array([float(err[:,:29].mean()),float(err[:,29:58].mean()),float(err[:,58:61].mean()/5),float(err[:,64:].mean())])
        # Reliability comes from unseen next transitions in record(), before fit.
        losses=[]
        for _ in range(4):
            pred=self.net(x);loss=((pred-y).square()*m).mean();self.optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.parameters(),1.);self.optimizer.step();self.fit_steps+=1;losses.append(float(loss.detach()))
        self.refresh_ready()
        return {'loss':np.mean(losses),'preupdate_error_ema':self.error_ema.tolist(),'ready':self.ready,'transitions':self.transitions,'fit_steps':self.fit_steps}
    def predict(self,s,z):
        state=copy.deepcopy(s);x=torch.tensor(np.r_[s.features(),z,force_log(s.history['force_w_N'][-1]).ravel()].astype(np.float32))[None]
        with torch.no_grad():delta=self.net(x)[0].numpy()
        old=vector(s);nxt=old+delta
        state.q=np.clip(s.q+np.clip(delta[:29],-.08,.08),state.limits[:,0],state.limits[:,1]);state.qvel=np.clip(nxt[29:58]*5,-5,5)
        state.center=s.center+np.clip(delta[58:61]/5,-.025,.025);state.rotation=Rotation.from_rotvec(nxt[61:64]).as_matrix()
        state.fk=state.kin.fk(state.q);state.wrist=state.fk['iiwa14_link_7'];state.age=s.age+6;state.fresh=False
        state.valid=s.valid and state.age<=30;state.confidence=s.confidence*np.exp(-.15);state.current_time+=.1
        target_force=np.sign(nxt[64:])*np.expm1(np.minimum(abs(nxt[64:]),4));target_force=target_force.reshape(5,3)
        base_pos=np.asarray(s.spec['robot_base_pos'])
        # Twelve different predicted physics states, each with its own FK and force.
        for i in range(1,13):
            alpha=i/12;q=s.q+alpha*(state.q-s.q);fk=state.kin.fk(q);rot=np.array([fk[n][:3,:3] for n in FINGERS]);pos=np.array([fk[n][:3,3]-base_pos for n in FINGERS])
            force=(1-alpha)*s.history['force_w_N'][-1]+alpha*target_force;local=np.einsum('fji,fj->fi',rot,force)
            sample={'force_w_N':force,'force_local_N':local,'position_base_m':pos,'rotation_base':rot,'time_s':s.current_time+i/120,'valid':s.history['valid'][-1]}
            for k in TACTILE_KEYS+['valid']:state.history[k][:-1]=state.history[k][1:];state.history[k][-1]=sample[k]
        state.last_sample_time=state.current_time;state.tick+=6;state.low=s.low+state.center[2]-s.center[2];state.lift=0 if state.z0 is None else min(state.center[2]-state.z0,state.low-state.zlow0)
        state.distances=np.array([np.linalg.norm(state.fk[n][:3,3]-state.center) for n in ['left_index_fingertip','left_middle_fingertip','left_ring_fingertip','left_thumb_fingertip','left_pinky_fingertip']])-np.min(state.size)/2
        state.now_hold=bool(s.now_hold and state.contacts.sum()>=2 and state.opposed_load and state.valid)
        # Raw cloud is never translated and reused as new vision evidence.
        state.cloud=None
        return state

class PeriodicHandoff:
    def __init__(self,models,dynamics,adapter,horizon=5):
        self.models=models;self.dynamics=dynamics;self.adapter=adapter;self.horizon=horizon;self.owner='A';self.pending=None;self.events=[];self.blocked=Counter();self.pool=ThreadPoolExecutor(2)
        self.actual_steps=0;self.last_switch=-1000;self.post=None;self.episode_id=0;self.last_sensor_time=0.
    def event(self,row):self.events.append(dict(row,episode=self.episode_id,sensor_time_s=self.last_sensor_time))
    def reset(self):
        if self.post is not None:self.event({'event':'post_window_interrupted','control_step':self.actual_steps,'held_steps':self.post['held_steps'],'qualified':None})
        self.owner='A';self.pending=None;self.post=None;self.last_switch=-1000;self.actual_steps=0;self.episode_id+=1
    def rollout(self,key,real):
        started=time.monotonic();s=copy.deepcopy(real);rows=[];model=self.models[key]
        digest=hashlib.sha256(s.features().tobytes()+b''.join(s.history[k].tobytes() for k in TACTILE_KEYS+['valid'])).hexdigest()
        for step in range(self.horizon):
            x,h,v=tensors([snapshot(s)])
            with torch.no_grad():dist,value=model(x,h,v);z=torch.tanh(dist.mean[0]).numpy()
            native=self.adapter.command_state(z,s);nxt=self.dynamics.predict(s,z);nxt.last_action=native.copy()
            rows.append({'step':step+1,'raw_action':dist.mean[0].numpy().copy(),'value':float(value[0]),'time_s':nxt.current_time,'q':nxt.q.copy(),'qvel':nxt.qvel.copy(),'wrist':nxt.wrist[:3,3].copy(),'wrist_velocity':(nxt.wrist[:3,3]-s.wrist[:3,3])/.1,'wrist_omega':Rotation.from_matrix(nxt.wrist[:3,:3]@s.wrist[:3,:3].T).as_rotvec()/.1,'hand_target':native[7:].copy(),
                'object_local':nxt.wrist[:3,:3].T@(nxt.center-nxt.wrist[:3,3]),'force':nxt.history['force_local_N'][-1].copy(),'force_delta':nxt.history['force_local_N'][-1]-s.history['force_local_N'][-1],
                'center':nxt.center.copy(),'goal_error':nxt.goal_error(),'action':z.copy(),'native':native.copy(),'feature_change':float(np.linalg.norm(nxt.features()-s.features()))})
            s=nxt
        return rows,started,time.monotonic(),digest
    def plan(self,real):
        self.last_sensor_time=real.current_time
        fa=self.pool.submit(self.rollout,'A',real);fb=self.pool.submit(self.rollout,'B',real);a,sa,ea,da=fa.result();b,sb,eb,db=fb.result();assert da==db,'A/B source observation or causal history differs'
        compatible=[]
        for i,(aa,bb) in enumerate(zip(a,b)):
            measures={'q_rms':float(np.sqrt(np.mean((aa['q']-bb['q'])**2))),'qvel_rms':float(np.sqrt(np.mean((aa['qvel']-bb['qvel'])**2))),
                'wrist_m':float(np.linalg.norm(aa['wrist']-bb['wrist'])),'wrist_velocity_m_s':float(np.linalg.norm(aa['wrist_velocity']-bb['wrist_velocity'])),'wrist_omega_rad_s':float(np.linalg.norm(aa['wrist_omega']-bb['wrist_omega'])),'hand_max':float(np.max(abs(aa['hand_target']-bb['hand_target']))),
                'object_relative_m':float(np.linalg.norm(aa['object_local']-bb['object_local'])),'force_N':float(np.linalg.norm(aa['force']-bb['force'])),
                'force_change_N':float(np.linalg.norm(aa['force_delta']-bb['force_delta']))}
            move=max(np.linalg.norm(aa['center']-real.center),np.linalg.norm(bb['center']-real.center))
            progress=real.goal_error()-bb['goal_error']
            compatible.append(i>=1 and measures['q_rms']<.06 and measures['qvel_rms']<.3 and measures['wrist_m']<.02 and measures['wrist_velocity_m_s']<.05 and measures['wrist_omega_rad_s']<.3 and measures['hand_max']<.25 and measures['object_relative_m']<.015 and measures['force_N']<2 and measures['force_change_N']<1 and move>.01 and progress>.005)
            aa['connection_metrics']=measures;aa['moving_object_m']=float(move);aa['downstream_progress_m']=float(progress);aa['connectable']=compatible[-1]
        reason='no_future_moving_connection';hit=next((i for i in range(1,len(compatible)) if compatible[i-1] and compatible[i]),None)
        if not self.dynamics.ready:reason='prediction_not_validated'
        elif not real.now_hold:reason='no_current_held_object'
        elif not real.valid or real.age>6:reason='vision_stale'
        elif hit is not None and self.owner=='A' and self.pending is None:
            self.pending={'due':self.actual_steps+6*hit,'boundary':a[hit-1]};reason='future_connection_pending'
        if self.owner=='B' and (not real.now_hold or real.age>12):
            self.owner='A';self.pending=None;self.last_switch=self.actual_steps;self.event({'event':'return_to_A','control_step':self.actual_steps,'reason':'hold_or_vision_lost'})
        if self.pending is not None and self.actual_steps>=self.pending['due']:
            boundary=self.pending['boundary'];qerr=float(np.sqrt(np.mean((real.q-boundary['q'])**2)))
            actual_local=real.wrist[:3,:3].T@(real.center-real.wrist[:3,3])
            actual_force=real.history['force_local_N'][-1]
            checks={'q_rms':qerr,'qvel_rms':float(np.sqrt(np.mean((real.qvel-boundary['qvel'])**2))),
                    'wrist_m':float(np.linalg.norm(real.wrist[:3,3]-boundary['wrist'])),'wrist_velocity_m_s':float(np.linalg.norm(real.wrist_velocity-boundary['wrist_velocity'])),'wrist_omega_rad_s':float(np.linalg.norm(real.wrist_omega-boundary['wrist_omega'])),
                    'object_relative_m':float(np.linalg.norm(actual_local-boundary['object_local'])),
                    'force_N':float(np.linalg.norm(actual_force-boundary['force'])),
                    'force_change_N':float(np.linalg.norm((actual_force-real.history['force_local_N'][-13])-boundary['force_delta'])),
                    'B_progress_m':real.goal_error()-b[-1]['goal_error']}
            connected=(real.now_hold and real.valid and real.age<=6 and checks['q_rms']<.08 and checks['qvel_rms']<.35
                and checks['wrist_m']<.025 and checks['wrist_velocity_m_s']<.06 and checks['wrist_omega_rad_s']<.4 and checks['object_relative_m']<.02 and checks['force_N']<2.5 and checks['force_change_N']<1.5
                and checks['B_progress_m']>.005 and np.max(abs(real.last_action[7:]-b[0]['hand_target']))<.25)
            if connected:
                self.owner='B';self.last_switch=self.actual_steps;self.event({'event':'takeover_B','control_step':self.actual_steps,'actual_boundary_checks':checks});self.post={'start':self.actual_steps,'center':real.center.copy(),'goal_error':real.goal_error(),'held_steps':0}
            else:self.event({'event':'boundary_rejected','control_step':self.actual_steps,'actual_boundary_checks':checks,'held':real.now_hold})
            self.pending=None
        self.blocked[reason]+=1
        trace={'method':'learned observable-state prediction, no simulator cloning','horizon':self.horizon,'dt_s':.1,'same_start_time_s':real.current_time,'source_input_hash_A':da,'source_input_hash_B':db,'blocking_conditions':[name for name,test in [('prediction_not_validated',not self.dynamics.ready),('no_current_held_object',not real.now_hold),('vision_stale',not real.valid or real.age>6),('no_future_moving_connection',hit is None)] if test],'A':a,'B':b,'reason':reason,'owner':self.owner,
            'compute_overlap_s':max(0,min(ea,eb)-max(sa,sb)),'wall_latency_s':max(ea,eb)-min(sa,sb),'prediction_error_ema':self.dynamics.error_ema.tolist()}
        return (a if self.owner=='A' else b)[0]['action'],trace
    def executed(self,state):
        self.last_sensor_time=state.current_time
        self.actual_steps+=1
        if self.post is not None:
            self.post['held_steps']+=int(state.now_hold)
            if self.actual_steps-self.post['start']>=30:
                self.event({'event':'post_takeover','control_step':self.actual_steps,'held_steps':self.post['held_steps'],'object_motion_m':float(np.linalg.norm(state.center-self.post['center'])),'goal_progress_m':self.post['goal_error']-state.goal_error(),'qualified':bool(self.post['held_steps']>=30 and state.valid and self.post['goal_error']-state.goal_error()>.01)});self.post=None
    def finish(self):
        if self.post is not None:self.event({'event':'post_window_interrupted','control_step':self.actual_steps,'held_steps':self.post['held_steps'],'qualified':None});self.post=None
    def close(self):self.pool.shutdown()
