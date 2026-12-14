"""Causal control receipts and attempt accounting from legal sensors only."""
from collections import Counter, deque
import math
import numpy as np
from .play_skill import TIPS

DT = 1 / 60

def quantiles(values):
    if not values:return None
    a=np.asarray(values)
    return dict(zip(['p50','p95','p99','max'],map(float,[*np.quantile(a,[.5,.95,.99]),a.max()])))

class TimingMonitor:
    def __init__(self,n,summary_window=3600):
        # The complete stream remains in timing.jsonl. Never rescan a growing
        # history on the control thread to publish a live status report.
        self.summary_window=summary_window;self.observed=0;self.overdue=0;self.lifetime_max={}
        self.n=n;self.previous_submit=None;self.intervals=deque(maxlen=summary_window);self.latencies=deque(maxlen=summary_window);self.total=deque(maxlen=summary_window);self.streak=0;self.longest=0;self.missed=0
        self.window=[deque(maxlen=60) for _ in range(n)];self.proofs={};self.sections={}
    def record(self,row):
        assert row['physics_delta']==2*self.n
        assert row['control_delta']==self.n
        assert all(x==row['tick'] for x in row['inference_ticks'])
        assert np.allclose(np.asarray(row['result_time_s'])-row['observation_time_s'],DT,atol=1e-8)
        interval=None if self.previous_submit is None else row['submit_wall_s']-self.previous_submit
        self.previous_submit=row['submit_wall_s']
        self.observed+=1
        latency=row.get('observation_to_submit_s',row['input_to_submit_s']);total=row.get('loop_wall_s',row['tick_wall_s'])
        self.latencies.append(latency);self.total.append(total)
        for key,value in [('observation_to_submit_s',latency),('tick_end_to_end_s',total)]:self.lifetime_max[key]=max(self.lifetime_max.get(key,0.),value)
        if interval is not None:
            self.intervals.append(interval);late=interval>DT;self.overdue+=int(late)
            self.lifetime_max['submission_interval_s']=max(self.lifetime_max.get('submission_interval_s',0.),interval)
            self.streak=self.streak+1 if late else 0;self.longest=max(self.longest,self.streak)
            self.missed+=max(0,int(math.ceil(interval/DT-1e-6))-1)
        row['submission_interval_s']=interval
        for k,v in row['sections_s'].items():self.sections.setdefault(k,deque(maxlen=self.summary_window)).append(v)
        for i in range(self.n):
            w=self.window[i]
            if row['prefix'][i]:w.clear();continue
            if w and w[-1]['episode']!=row['episodes'][i]:w.clear()
            w.append(dict(tick=row['tick'],episode=row['episodes'][i],actor_call=row['actor_calls'][i],time=row['observation_time_s'][i]))
            if len(w)==60 and i not in self.proofs:
                assert len({x['actor_call'] for x in w})==60
                assert all(b['tick']==a['tick']+1 for a,b in zip(w,list(w)[1:]))
                self.proofs[i]=dict(env=i,episode=w[0]['episode'],first_tick=w[0]['tick'],last_tick=w[-1]['tick'],physics_steps=120,decisions=60,submitted_commands=60,simulation_duration_s=1.,call_ids=[x['actor_call'] for x in w])
    def summary(self):
        return dict(policy_hz=60,physics_hz=120,missing_simulation_policy_ticks=0,missed_wall_deadline_formula='sum(max(ceil(submission_interval / (1/60))-1,0))',observed_ticks=self.observed,quantile_scope=f'latest {self.summary_window} ticks; exact full history in timing.jsonl',quantile_window_samples=len(self.latencies),lifetime_max_s=self.lifetime_max.copy(),observation_to_submit_s=quantiles(self.latencies),tick_end_to_end_s=quantiles(self.total),submission_interval_s=quantiles(self.intervals),deadline_s=DT,overdue_intervals=self.overdue,missed_wall_deadlines=self.missed,longest_consecutive_overdue=self.longest,sections_s={k:quantiles(v) for k,v in self.sections.items()},continuous_60_tick_proofs=self.proofs,real_time_deadline_met=bool(self.intervals and self.overdue==0))

STAGES=['near','closure','two_sides','opposed_load','loaded_wrist_up','visible_lift','stable_hold','delivery']
class AttemptMonitor:
    def __init__(self,n):
        self.active=[None]*n;self.previous_close=[False]*n;self.sequence=[0]*n;self.finished=deque(maxlen=100);self.pending_finished=[];self.completed=0;self.stage_counts=np.zeros((3,8),dtype=int);self.sample_counts=Counter();self.ppo_counts=Counter()
    def update(self,i,s,z,role,episode,tick,warm,delivered=False):
        if warm:return None
        self.sample_counts[role]+=1
        tips=np.array([s.fk[k][:3,3] for k in TIPS]);thumb=tips[3];opponent=(tips[0]+tips[1])/2
        aperture=float(np.linalg.norm(thumb-opponent));a=thumb-s.center;b=opponent-s.center
        near=bool(s.valid and s.distances.min()<.05)
        close=bool(np.mean(z[7:10])>-.45)
        sides=bool(s.valid and np.dot(a,b)<0 and s.distances[3]<.04 and min(s.distances[:2])<.04)
        stages=[near,near and close,sides,bool(s.opposed_load and sides),bool(s.opposed_load and sides and s.wrist_velocity[2]>.005),bool(s.valid and s.fresh and s.lift>.018 and s.opposed_load and sides),bool(s.now_hold),bool(delivered)]
        row=self.active[i]
        if row is None and near:
            self.sequence[i]+=1;row=dict(env=i,episode=episode,attempt=self.sequence[i],role=role,start_tick=tick,last_tick=tick,entered=[False]*8,judgable=[False]*8,passed=[False]*8,missing_visual_ticks=0,max_lift_m=0.,max_loaded_wrist_up_m_s=0.,min_aperture_m=aperture,start_aperture_m=aperture,opening_ticks=0)
            self.active[i]=row
        diagnostic=dict(grip_barycenter_error_m=float(np.linalg.norm(tips[[3,0,1]].mean(0)-s.center)) if s.valid else None,tip_positions_m=tips.tolist(),aperture_m=aperture,distances_m=s.distances.tolist(),close_command=close,two_sides=sides,wrist_position_m=s.wrist[:3,3].tolist(),wrist_velocity_m_s=s.wrist_velocity.tolist(),source_visual_time_s=getattr(s,'visual_time',s.current_time-s.age/60))
        if row is not None:
            row['last_tick']=tick;row['missing_visual_ticks']+=int(not s.valid)
            row['max_lift_m']=max(row['max_lift_m'],s.lift if s.valid else 0)
            if s.opposed_load:row['max_loaded_wrist_up_m_s']=max(row['max_loaded_wrist_up_m_s'],float(s.wrist_velocity[2]))
            for j in range(8):
                entered=j==0 or row['passed'][j-1]
                row['entered'][j]|=entered
                judge=entered and s.valid and (s.fresh if j>=5 else True)
                row['judgable'][j]|=judge;row['passed'][j]|=bool(judge and stages[j])
            row['min_aperture_m']=min(row['min_aperture_m'],aperture)
            opening=aperture-row['min_aperture_m']>.01 and not close and not s.opposed_load
            row['opening_ticks']=row['opening_ticks']+1 if opening else 0
            reopened=row['opening_ticks']>=6 and row['start_aperture_m']-row['min_aperture_m']>.005 and row['passed'][1]
            left=s.valid and s.distances.min()>.10
            if reopened or left:self.finish(i,'reopen' if reopened else 'leave',tick)
        self.previous_close[i]=close
        return diagnostic
    def finish(self,i,reason,tick):
        row=self.active[i]
        if row is not None:
            row['end_tick']=tick;row['end_reason']=reason;self.finished.append(row);self.pending_finished.append(row);self.completed+=1;self.active[i]=None
            self.stage_counts+=np.array([row[k] for k in ('entered','judgable','passed')],dtype=int)
            return row
    def drain_finished(self):
        rows=self.pending_finished;self.pending_finished=[];return rows
    def summary(self,wall_s,roles):
        active=[x for x in self.active if x is not None];rows=list(self.finished)+active;stages={};counts=self.stage_counts.copy()
        for row in active:counts+=np.array([row[k] for k in ('entered','judgable','passed')],dtype=int)
        for j,k in enumerate(STAGES):
            enter,judge,passed=map(int,counts[:,j])
            stages[k]=dict(entered=enter,judgable=judge,passed=passed,status='未触达' if not enter else '不可判' if not judge else '有通过' if passed else '未通过')
        total=self.completed+len(active)
        return dict(active_envs=dict(Counter(roles)),sampled_transitions=dict(self.sample_counts),transitions_used_in_ppo=dict(self.ppo_counts),attempts=total,completed_attempts=self.completed,attempts_per_wall_minute=total/max(wall_s/60,1e-9),stages=stages,attempts_detail=rows,attempts_detail_scope='last 100 completed plus active; all completed in attempts.jsonl')
