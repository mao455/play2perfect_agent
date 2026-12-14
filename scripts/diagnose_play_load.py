"""Trace a legal opposed-load opportunity through target, bounded IK and measured FK."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import sys
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--out',required=True);p.add_argument('--loaded-up',action='store_true');a=p.parse_args();r=Path(a.run);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(r/'source/src'))
from p2p_agent.kinematics import Kinematics
from p2p_agent.play_skill import TargetAdapter
def read(name):
 rows=[]
 for line in (r/name).open():
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:break
 return rows
rows=read('control.jsonl');actors={x['cycle']:x for x in read('actor_decisions.jsonl')};controls={x['cycle']:x for x in read('executed_controls.jsonl')};spec=json.load(open(r/'public_spec.json'));kin=Kinematics(spec);limits=np.array(spec['joint_limits_rad']);ad=TargetAdapter(kin,limits)
qualified=[x for x in rows if x['role']=='A' and x['observation']['valid'] and x['observation']['opposed_load'] and x['diagnostic']['two_sides'] and (not a.loaded_up or x['diagnostic']['wrist_velocity_m_s'][2]>.005)]
if not qualified:print('No visible two-sided opposed-load opportunity yet');raise SystemExit()
first=qualified[0];env=first['env'];tick=first['cycle'];result=[]
for x in rows:
 t=x['cycle']
 if x['env']!=env or not tick-30<=t<=tick+60:continue
 f=np.array(actors[t]['features'][env]);q=np.array(controls[t]['qpos_before'][env]);w,j=kin.wrist_jacobian(q);axis=f[90:96].reshape(2,3).T;rot=np.c_[axis,np.cross(axis[:,0],axis[:,1])];state=SimpleNamespace(q=q,wrist=w,center=w[:3,3]+w[:3,:3]@(f[87:90]/5),rotation=w[:3,:3]@rot,valid=bool(f[118]))
 z=np.array(actors[t]['physical_targets'][env]);target,R=ad.target(z,state);cmd=np.array(x['command']);dq=.15*cmd[:7];velocity=j@dq;desired=(target-w[:3,3])*3
 result.append(dict(tick=t,env=env,episode=x['episode'],time_s=x['time_s'],valid=x['observation']['valid'],geometry_reason=x['observation'].get('geometry_reason'),two_sides=x['diagnostic']['two_sides'],opposed=x['observation']['opposed_load'],desired_wrist_velocity_m_s=desired.tolist(),ik_wrist_velocity_m_s=velocity[:3].tolist(),measured_wrist_velocity_m_s=x['diagnostic']['wrist_velocity_m_s'],measured_wrist_m=x['diagnostic']['wrist_position_m'],finger_target=z[6:].tolist(),joint_targets_rad=x['joint_targets_rad'],qpos=x['qpos'],force_local_N=x['force_local_N'][-1],object_center=x['observation']['center'],lift_proxy=x['observation']['lift_m']))
(out/'first_load_window.json').write_text(json.dumps(result,indent=2))
print('First qualified load:',dict(env=env,tick=tick,episode=first['episode']))
for x in result:
 if x['opposed'] or x['tick']%10==0:print(json.dumps({k:v for k,v in x.items() if k not in ['joint_targets_rad','qpos','force_local_N','finger_target']}))
