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


def policy_at_state(model,key,state):
    x,h,v=tensors([snapshot(state)]);intent=getattr(state,'policy_intent',None) if key=='A' else None
    if getattr(model,'intent_dim',0) and intent is not None:
        return model(x,h,v,torch.tensor(intent,dtype=torch.float32)[None],torch.tensor([True]))
    return model(x,h,v)


def force_log(f):return np.sign(f)*np.log1p(np.abs(f))

def vector(s):
    return np.r_[s.q,s.qvel/5,s.center*5,Rotation.from_matrix(s.rotation).as_rotvec(),force_log(s.history['force_w_N'][-1]).ravel()].astype(np.float32)

class ObservedDynamics(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Linear(n+12+15,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,79))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.buffer=deque(maxlen=16000);self.transitions=0;self.fit_steps=0;self.error_ema=np.ones(4);self.ready=False;self.object_error_window=deque(maxlen=100)
        self.optimizer=torch.optim.Adam(self.parameters(),lr=3e-4)
        self.visual_sequences=deque(maxlen=2000);self.visual_streams={}
    @staticmethod
    def capture(state):
        # Only the sufficient legal data for the recorded transition; no scene,
        # URDF tree, RGB cloud or calibration copy on the control critical path.
        from types import SimpleNamespace
        feature=state.features().copy()
        return SimpleNamespace(features=lambda:feature,q=state.q.copy(),qvel=state.qvel.copy(),center=state.center.copy(),rotation=state.rotation.copy(),history={'force_w_N':state.history['force_w_N'][-1:].copy()},valid=state.valid)
    def record(self,before,z,after,store=True):
        inp=np.r_[before.features(),z,force_log(before.history['force_w_N'][-1]).ravel()].astype(np.float32);target=vector(after)-vector(before)
        mask=np.ones(79,np.float32)
        # Cached RGB is not a new zero-displacement measurement at 60 Hz.
        mask[58:64]=0
        with torch.no_grad():error=np.abs(self.net(torch.tensor(inp)[None])[0].numpy()-target)*mask
        errors=np.array([error[:29].mean(),error[29:58].mean(),error[58:61].mean()/5,error[64:].mean()])
        self.error_ema[[0,1,3]]=.99*self.error_ema[[0,1,3]]+.01*errors[[0,1,3]]
        uid=getattr(after,'env_uid',0);generation=getattr(after,'generation',0)
        stream=self.visual_streams.get(uid)
        if stream is None or stream['generation']!=generation:
            stream=dict(generation=generation,steps=deque(maxlen=120),baseline=None);self.visual_streams[uid]=stream
        if hasattr(after,'current_time'):stream['steps'].append((after.current_time,inp.copy()))
        if after.valid and getattr(after,'fresh',False) and hasattr(after,'visual_time'):
            stamp=after.visual_time;observed=vector(after)[58:64].copy();base=stream['baseline']
            if base is not None and stamp>base[0]:
                sequence=[x for t,x in stream['steps'] if base[0]+1e-8<t<=stamp+1e-8]
                expected=round((stamp-base[0])*60)
                if len(sequence)==expected and 1<=expected<=30:
                    xx=np.stack(sequence);target_rgb=observed-base[1]
                    with torch.no_grad():pred_rgb=self.net(torch.tensor(xx))[:,58:64].sum(0).numpy()
                    error_rgb=float(np.abs(pred_rgb[:3]-target_rgb[:3]).mean()/5)
                    self.error_ema[2]=.99*self.error_ema[2]+.01*error_rgb;self.object_error_window.append(error_rgb)
                    if store:self.visual_sequences.append((xx,target_rgb))
            stream['baseline']=(stamp,observed)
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
        rgb_batch=[]
        if self.visual_sequences:
            indices=rng.choice(len(self.visual_sequences),min(16,len(self.visual_sequences)),replace=False)
            rgb_batch=[self.visual_sequences[i] for i in indices]
        losses=[]
        for _ in range(4):
            pred=self.net(x);loss=((pred-y).square()*m).mean()
            if rgb_batch:
                lengths=[len(xx) for xx,yy in rgb_batch];xx=torch.tensor(np.concatenate([xx for xx,yy in rgb_batch]));yy=torch.tensor(np.stack([yy for xx,yy in rgb_batch]))
                predicted=torch.stack([z.sum(0) for z in self.net(xx)[:,58:64].split(lengths)])
                loss=loss+(predicted-yy).square().mean()
            self.optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.parameters(),1.);self.optimizer.step();self.fit_steps+=1;losses.append(float(loss.detach()))
        self.refresh_ready()
        return {'loss':np.mean(losses),'preupdate_error_ema':self.error_ema.tolist(),'ready':self.ready,'transitions':self.transitions,'fit_steps':self.fit_steps,'rgb_intervals':len(self.visual_sequences)}
    def predict(self,s,z,native=None):
        state=copy.deepcopy(s);x=torch.tensor(np.r_[s.features(),z,force_log(s.history['force_w_N'][-1]).ravel()].astype(np.float32))[None]
        with torch.no_grad():delta=self.net(x)[0].numpy()
        old=vector(s);nxt=old+delta
        state.q=np.clip(s.q+np.clip(delta[:29],-.08/6,.08/6),state.limits[:,0],state.limits[:,1]);state.qvel=np.clip(nxt[29:58]*5,-5,5)
        state.center=s.center+np.clip(delta[58:61]/5,-.025/6,.025/6);state.rotation=Rotation.from_rotvec(nxt[61:64]).as_matrix()
        state.fk=state.kin.fk(state.q);state.wrist=state.fk['iiwa14_link_7'];state.age=s.age+1;state.fresh=False
        state.valid=s.valid and state.age<=30;state.confidence=s.confidence*np.exp(-.15/6);state.current_time+=1/60
        target_force=np.sign(nxt[64:])*np.expm1(np.minimum(abs(nxt[64:]),4));target_force=target_force.reshape(5,3)
        base_pos=np.asarray(s.spec['robot_base_pos'])
        # Two different predicted physics states, each with its own FK and force.
        for i in range(1,3):
            alpha=i/2;q=s.q+alpha*(state.q-s.q);fk=state.kin.fk(q);rot=np.array([fk[n][:3,:3] for n in FINGERS]);pos=np.array([fk[n][:3,3]-base_pos for n in FINGERS])
            force=(1-alpha)*s.history['force_w_N'][-1]+alpha*target_force;local=np.einsum('fji,fj->fi',rot,force)
            sample={'force_w_N':force,'force_local_N':local,'position_base_m':pos,'rotation_base':rot,'time_s':s.current_time+i/120,'valid':s.history['valid'][-1]}
            for k in TACTILE_KEYS+['valid']:state.history[k][:-1]=state.history[k][1:];state.history[k][-1]=sample[k]
        if native is not None and hasattr(s,'joint_targets'):
            targets=s.joint_targets.copy();raw_arm=np.clip(targets[:7]+1.5/60*native[:7],s.limits[:7,0],s.limits[:7,1]);targets[:7]=.1*raw_arm+.9*targets[:7]
            hand=s.limits[7:,0]+.5*(native[7:]+1)*np.diff(s.limits[7:],axis=1)[:,0];targets[7:]=.1*hand+.9*targets[7:];state.joint_targets=targets
            state.trace['target_prediction_assumption']='nominal command, actual delay uncertainty checked at measured boundary'
        state.last_sample_time=state.current_time;state.tick+=1;state.low=s.low+state.center[2]-s.center[2];state.lift=0 if state.z0 is None else min(state.center[2]-state.z0,state.low-state.zlow0)
        state.distances=np.array([np.linalg.norm(state.fk[n][:3,3]-state.center) for n in ['left_index_fingertip','left_middle_fingertip','left_ring_fingertip','left_thumb_fingertip','left_pinky_fingertip']])-np.min(state.size)/2
        state.now_hold=bool(s.now_hold and state.contacts.sum()>=2 and state.opposed_load and state.valid)
        # Raw cloud is never translated and reused as new vision evidence.
        state.cloud=None
        return state

class PeriodicHandoff:
    """Asynchronous 0.5 s predictions; current actor always runs from real feedback.

    Forecasts only nominate a boundary. A separate B continuation is constructed
    from the actual executed prefix at that boundary; expired checks cannot switch.
    """
    def __init__(self,models,dynamics,adapter,horizon=30):
        self.models=models;self.dynamics=dynamics;self.adapter=adapter;self.horizon=horizon
        self.owner='A';self.pending=None;self.events=[];self.blocked=Counter();self.pool=ThreadPoolExecutor(2)
        self.actual_steps=0;self.last_switch=-1000;self.post=None;self.episode_id=0;self.last_sensor_time=0.;self.future=None;self.recheck=None
    def event(self,row):self.events.append(dict(row,episode=self.episode_id,sensor_time_s=self.last_sensor_time))
    def reset(self):
        if self.post is not None:self.event({'event':'post_window_interrupted','held_steps':self.post['held_steps'],'qualified':None})
        self.owner='A';self.pending=None;self.post=None;self.actual_steps=0;self.episode_id+=1
        if self.future is not None:
            for f in self.future['jobs']:f.cancel()
        if self.recheck is not None:self.recheck['job'].cancel()
        self.future=self.recheck=None
    def rollout(self,key,real):
        started=time.monotonic();s=copy.deepcopy(real);rows=[];model=self.models[key]
        digest=hashlib.sha256(s.features().tobytes()+b''.join(s.history[k].tobytes() for k in TACTILE_KEYS+['valid'])).hexdigest()
        for step in range(self.horizon):
            x,h,v=tensors([snapshot(s)])
            with torch.no_grad():dist,value=policy_at_state(model,key,s);z=torch.tanh(dist.mean[0]).numpy()
            native=self.adapter.command_state(z,s);nxt=self.dynamics.predict(s,z,native=native);nxt.last_action=native.copy()
            rows.append({'intent':getattr(s,'policy_intent',None) if key=='A' else None,'step':step+1,'raw_action':dist.mean[0].numpy().copy(),'value':float(value[0]),'time_s':nxt.current_time,'q':nxt.q.copy(),'qvel':nxt.qvel.copy(),'wrist':nxt.wrist[:3,3].copy(),'wrist_velocity':(nxt.wrist[:3,3]-s.wrist[:3,3])/(1/60),'wrist_omega':Rotation.from_matrix(nxt.wrist[:3,:3]@s.wrist[:3,:3].T).as_rotvec()/(1/60),'hand_target':native[7:].copy(),
                'object_local':nxt.wrist[:3,:3].T@(nxt.center-nxt.wrist[:3,3]),'force':nxt.history['force_local_N'][-1].copy(),'force_rate_N_s':(nxt.history['force_local_N'][-1]-s.history['force_local_N'][-1])*60,
                'center':nxt.center.copy(),'goal_error':nxt.goal_error(),'action':z.copy(),'native':native.copy(),'feature_change':float(np.linalg.norm(nxt.features()-s.features()))})
            s=nxt
        return rows,started,time.monotonic(),digest
    @staticmethod
    def mismatch(real,row):
        return dict(q_rms=float(np.sqrt(np.mean((real.q-row['q'])**2))),
            qvel_rms=float(np.sqrt(np.mean((real.qvel-row['qvel'])**2))),
            wrist_m=float(np.linalg.norm(real.wrist[:3,3]-row['wrist'])),
            wrist_velocity_m_s=float(np.linalg.norm(real.wrist_velocity-row['wrist_velocity'])),
            wrist_omega_rad_s=float(np.linalg.norm(real.wrist_omega-row['wrist_omega'])),
            object_relative_m=float(np.linalg.norm(real.wrist[:3,:3].T@(real.center-real.wrist[:3,3])-row['object_local'])),
            force_N=float(np.linalg.norm(real.history['force_local_N'][-1]-row['force'])),
            force_rate_error_N_s=float(np.linalg.norm((real.history['force_local_N'][-1]-real.history['force_local_N'][-3])*60-row['force_rate_N_s'])),
            hand_max=float(np.max(abs(real.last_action[7:]-row['hand_target']))))
    @staticmethod
    def acceptable(m):
        return all(m[k]<v for k,v in dict(q_rms=.08,qvel_rms=.35,wrist_m=.025,wrist_velocity_m_s=.06,wrist_omega_rad_s=.4,object_relative_m=.02,force_N=2.5,force_rate_error_N_s=15.,hand_max=.25).items())
    def plan(self,real,live_candidates=None):
        started=time.monotonic();self.last_sensor_time=real.current_time;forecast=None;reason='no_current_held_object'
        # The live, same-tick A/B candidates are never taken from a forecast.
        live=live_candidates
        if live is None:
            x,h,v=tensors([snapshot(real)]);live={}
            with torch.no_grad():
                for k in ['A','B']:live[k]=torch.tanh(policy_at_state(self.models[k],k,real)[0].mean[0]).numpy()
        eligible=bool(real.now_hold and real.valid and real.age<=6 and self.dynamics.ready)
        if self.owner=='B' and not eligible:
            self.owner='A';self.pending=None;self.event({'event':'return_to_A','control_step':self.actual_steps,'reason':'hold_or_vision_lost'})
        if self.recheck is not None and self.recheck['job'].done():
            check=self.recheck;self.recheck=None;rows,sa,ea,digest=check['job'].result()
            elapsed=real.current_time-check['time'];index=round(elapsed*60)-1
            # At most 50ms late, and still on the measured continuation prefix.
            if eligible and check['episode']==self.episode_id and 0<=index<len(rows) and elapsed<=.05:
                measures=self.mismatch(real,rows[index]);progress=check['goal_error']-rows[-1]['goal_error']
                if self.acceptable(measures) and progress>.005:
                    self.owner='B';self.event({'event':'takeover_B','actual_boundary_checks':measures,'B_progress_m':progress,'actual_prefix_time_s':check['time']})
                    self.post={'start':self.actual_steps,'center':real.center.copy(),'goal_error':real.goal_error(),'held_steps':0}
                else:self.event({'event':'boundary_rejected','actual_boundary_checks':measures,'B_progress_m':progress})
            else:self.blocked['expired_actual_prefix_recheck']+=1
        if self.future is not None and all(f.done() for f in self.future['jobs']):
            f=self.future;self.future=None
            aa,sa,ea,da=f['jobs'][0].result();bb,sb,eb,db=f['jobs'][1].result();assert da==db
            age=real.current_time-f['time'];hit=None
            if eligible and f['episode']==self.episode_id and age<.5:
                compatible=[]
                for i,(a,b) in enumerate(zip(aa,bb)):
                    match=(np.sqrt(np.mean((a['q']-b['q'])**2))<.06 and np.sqrt(np.mean((a['qvel']-b['qvel'])**2))<.3
                        and np.linalg.norm(a['wrist']-b['wrist'])<.02 and np.linalg.norm(a['wrist_velocity']-b['wrist_velocity'])<.05
                        and np.linalg.norm(a['wrist_omega']-b['wrist_omega'])<.3 and np.max(abs(a['hand_target']-b['hand_target']))<.25
                        and np.linalg.norm(a['object_local']-b['object_local'])<.015 and np.linalg.norm(a['force']-b['force'])<2
                        and np.linalg.norm(a['force_rate_N_s']-b['force_rate_N_s'])<10 and np.linalg.norm(a['center']-f['center'])>.01
                        and f['goal_error']-b['goal_error']>.005)
                    compatible.append(match)
                    if i>=6 and all(compatible[i-6:i+1]) and a['time_s']>real.current_time+1/60 and hit is None:hit=i
                reached=min(len(aa)-1,max(0,round(age*60)-1))
                if not self.acceptable(self.mismatch(real,aa[reached])):hit=None;self.blocked['forecast_actual_prefix_mismatch']+=1
                if hit is not None and self.pending is None:self.pending=aa[hit]
            else:self.blocked['expired_or_ineligible_forecast']+=1
            forecast=dict(horizon=self.horizon,dt_s=1/60,same_start_time_s=f['time'],source_input_hash_A=da,source_input_hash_B=db,A=aa,B=bb,wall_latency_s=max(ea,eb)-min(sa,sb),simulation_age_s=age,candidate_index=hit)
        if self.pending is not None and real.current_time>=self.pending['time_s']:
            boundary=self.pending;self.pending=None;checks=self.mismatch(real,boundary)
            if eligible and real.current_time-boundary['time_s']<=1/60+1e-8 and self.acceptable(checks) and self.recheck is None:
                self.recheck=dict(job=self.pool.submit(self.rollout,'B',copy.deepcopy(real)),time=real.current_time,episode=self.episode_id,goal_error=real.goal_error())
                self.event({'event':'actual_prefix_B_recheck_started','checks':checks})
            else:self.event({'event':'boundary_rejected','actual_boundary_checks':checks})
        if eligible and self.future is None and self.owner=='A':
            source=copy.deepcopy(real)
            self.future=dict(jobs=[self.pool.submit(self.rollout,k,source) for k in ['A','B']],time=real.current_time,episode=self.episode_id,center=real.center.copy(),goal_error=real.goal_error())
            reason='asynchronous_prediction_pending'
        elif not self.dynamics.ready:reason='prediction_not_validated'
        self.blocked[reason]+=1
        return live[self.owner],dict(owner=self.owner,reason=reason,forecast=forecast,nonblocking_poll_s=time.monotonic()-started)
    def executed(self,state):
        self.last_sensor_time=state.current_time;self.actual_steps+=1
        if self.post is not None:
            self.post['held_steps']+=int(state.now_hold)
            if self.actual_steps-self.post['start']>=30:
                self.event({'event':'post_takeover','control_step':self.actual_steps,'held_steps':self.post['held_steps'],'object_motion_m':float(np.linalg.norm(state.center-self.post['center'])),'goal_progress_m':self.post['goal_error']-state.goal_error(),'qualified':bool(self.post['held_steps']>=30 and state.valid and self.post['goal_error']-state.goal_error()>.01)});self.post=None
    def finish(self):
        if self.post is not None:self.event({'event':'post_window_interrupted','held_steps':self.post['held_steps'],'qualified':None});self.post=None
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
