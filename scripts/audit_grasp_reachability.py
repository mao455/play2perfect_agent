"""Public-model offline IK diagnostic; never reads live object or physics truth."""
from pathlib import Path
import json,sys,time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.kinematics import Kinematics
r=ROOT/'runs/020_aperture_differential_dev16';out=ROOT/'runs/025_public_ik_audit';out.mkdir(exist_ok=False);start=time.monotonic()
s=json.loads((r/'public_spec.json').read_text());kin=Kinematics(s);limits=np.array(s['joint_limits_rad'])[:7];lo=limits[:,0]+.005;hi=limits[:,1]-.005
traces=[x for x in map(json.loads,(r/'diagnostics.jsonl').read_text().splitlines()) if x['episode']==9 and x['program'].get('stage')=='carry']
issued={x['episode_step']:x for x in map(json.loads,(r/'control_journal.jsonl').read_text().splitlines()) if x['event']=='issued' and x['episode']==9}
rows=[];rng=np.random.default_rng(52)
for trace in [traces[0],traces[-1]]:
 step=trace['step']-1;q=np.array(issued[step]['qpos']);target=np.array(trace['program']['desired_wrist']);solutions=[]
 for i in range(20):
  initial=q[:7] if i==0 else np.array(trace['program']['qtarget']) if i==1 else np.clip(q[:7]+rng.normal(0,1.2,7),lo,hi)
  def residual(qa):
   qq=q.copy();qq[:7]=qa;t=kin.fk(qq)['iiwa14_link_7']
   return np.r_[(t[:3,3]-target[:3,3])*10,Rotation.from_matrix(target[:3,:3]@t[:3,:3].T).as_rotvec(),.001*(qa-q[:7])]
  sol=least_squares(residual,np.clip(initial,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=180)
  qq=q.copy();qq[:7]=sol.x;t=kin.fk(qq)['iiwa14_link_7'];pos=float(np.linalg.norm(t[:3,3]-target[:3,3]));angle=float(Rotation.from_matrix(target[:3,:3]@t[:3,:3].T).magnitude())
  solutions.append({'position_residual_m':pos,'angle_residual_rad':angle,'max_joint_travel_rad':float(np.max(np.abs(sol.x-q[:7]))),'nominal_target_travel_s_at_0p15':float(np.max(np.abs(sol.x-q[:7]))/.15),'q':sol.x.tolist()})
 valid=[x for x in solutions if x['position_residual_m']<.0075 and x['angle_residual_rad']<.08]
 row={'step':step,'remaining_native_no_progress_s':(601-step)/60,'best_found':min(valid,key=lambda x:x['nominal_target_travel_s_at_0p15']) if valid else None,'solutions':solutions};rows.append(row)
 print(step,'valid',len(valid),'best',row['best_found'],flush=True)
(out/'results.json').write_text(json.dumps({'source':str(r),'inputs':'public URDF, own qpos, RGB-estimated attachment and hole','controls':0,'wall_s':time.monotonic()-start,'caveat':'Local IK search and fixed RGB attachment assumption; best-found travel is not a proven global lower bound or physical impossibility result. Actuator dynamics and collision path unmodeled.','rows':rows},indent=2))
