"""Recount attempts and audit fresh calls from actual training records, no simulator."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from p2p_agent.play_monitor import AttemptMonitor
from p2p_agent.play_skill import TIPS
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--out',required=True);a=p.parse_args();r=Path(a.run);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
request=json.loads((r/'request.json').read_text());n=request['num_envs'];m=AttemptMonitor(n)
actors={x['cycle']:x for x in map(json.loads,(r/'actor_decisions.jsonl').open())}
prior_episode={};first_load=[];all_frames=0;close_geometry=[]
for line in (r/'control.jsonl').open():
 try:x=json.loads(line)
 except json.JSONDecodeError:continue
 d=x.get('diagnostic');i=x['env'];tick=x['cycle']
 if d is None:continue
 o=x['observation'];w=np.eye(4);w[:3,3]=d['wrist_position_m'];fk={}
 for k,v in zip(TIPS,d['tip_positions_m']):
  f=np.eye(4);f[:3,3]=v;fk[k]=f
 s=SimpleNamespace(valid=o['valid'],fresh=o['fresh'],center=np.array(o['center']),distances=np.array(d['distances_m']),fk=fk,opposed_load=o['opposed_load'],wrist_velocity=np.array(d['wrist_velocity_m_s']),wrist=w,lift=o['lift_m'],now_hold=o['now_hold'],current_time=x['time_s'],age=o['age_steps'])
 if prior_episode.get(i,x['episode'])!=x['episode']:m.finish(i,'episode_end',tick-1)
 prior_episode[i]=x['episode'];z=np.array(actors[tick]['physical_targets'][i]);m.update(i,s,z,x['role'],x['episode'],tick,False)
 all_frames+=1
 if o['opposed_load']:first_load.append(dict(env=i,tick=tick,observation=o,diagnostic=d))
 if d['two_sides'] and len(close_geometry)<6:close_geometry.append(dict(env=i,tick=tick,observation=o,diagnostic=d,command=x['command'],qpos=x['qpos'],joint_targets_rad=x['joint_targets_rad'],force_local_N=x['force_local_N']))
for x in map(json.loads,(r/'updates.jsonl').open()):m.ppo_counts[x['role']]+=x['samples']
receipt=json.loads((r/'receipt.json').read_text());summary=m.summary(receipt['wall_s'],['A']*n)
summary['source_run']=str(r);summary['scope']='legal normal training replay; measured reopening debounce, no action-noise attempt inflation';summary['first_opposed_load_records']=first_load[:3];summary['two_sides_examples']=close_geometry
(out/'attempt_audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));summary.pop('attempts_detail');summary.pop('two_sides_examples');print(json.dumps(summary,ensure_ascii=False,indent=2))
