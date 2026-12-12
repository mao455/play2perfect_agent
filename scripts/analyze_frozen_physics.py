"""Post-freeze, post-all-conditions physical audit. Never feed outputs into training."""
from pathlib import Path
from collections import defaultdict
import sys,json
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.kinematics import Kinematics
manifest=Path(sys.argv[1]);protocol=json.loads(manifest.read_text())
outdir=Path(sys.argv[2]) if len(sys.argv)>2 else manifest.parent/'physical_audit_v1'
# Check completion metadata for every condition before reading any privileged row.
for c in protocol['conditions'].values():
 if not (ROOT/c['run']/'process_receipt.json').exists():raise RuntimeError('All preregistered conditions must finish before truth audit')
 if len(json.loads((ROOT/c['run']/'results.json').read_text())['episodes'])!=protocol['episodes']:raise RuntimeError('Incomplete preregistered denominator')

def geometry():
 a=np.stack(np.meshgrid(np.linspace(-.125,.125,51),[-.015,.015],[-.01,.01],indexing='ij'),-1).reshape(-1,3)
 b=np.stack(np.meshgrid([.105,.125],np.linspace(-.015,.065,17),[-.01,.01],indexing='ij'),-1).reshape(-1,3)
 return np.r_[a,b]
outdir.mkdir(parents=True,exist_ok=False)
points=geometry();output={}
for name,c in protocol['conditions'].items():
 run=ROOT/c['run']
 if not c.get('physical_audit',False):continue
 dest=outdir/name;dest.mkdir()
 spec=json.loads((run/'public_spec.json').read_text());kin=Kinematics(spec)
 public={}
 for line in (run/'control_journal.jsonl').open():
  r=json.loads(line)
  if r.get('event')=='issued':public[r['episode'],r['step']]=r
 truth=defaultdict(list)
 for line in (run/'isolated_physical_audit.jsonl').open():
  r=json.loads(line)
  if r.get('phase')=='post':truth[r['episode']].append(r)
 episodes=json.loads((run/'episodes.json').read_text());rows=[]
 for ep in episodes:
  arr=truth[ep['episode']];pos=[];local=[];local_rot=[];clearance=[];wrists=[];steps=[];holes=[]
  for r in arr:
   q=np.asarray(r['qpos_canonical']);w=kin.fk(q)['iiwa14_link_7'];p=np.array(r['object_position_w']);qo=np.array(r['object_quaternion_wxyz']);rot=Rotation.from_quat(qo[[1,2,3,0]]).as_matrix()
   hp=np.array(r['hole_position_w']);qh=np.array(r['hole_quaternion_wxyz']);hr=Rotation.from_quat(qh[[1,2,3,0]]).as_matrix()
   world=points@rot.T+p;in_hole=(world-hp)@hr
   # Public rectangular fixture wall top: z=.06, outer 80 mm, opening21x31 mm.
   over_wall=(np.abs(in_hole[:,0])<=.04)&(np.abs(in_hole[:,1])<=.04)&((np.abs(in_hole[:,0])>=.0105)|(np.abs(in_hole[:,1])>=.0155))
   min_clear=float((world[:,2]-r['table_top_world_z']).min())
   if over_wall.any():min_clear=min(min_clear,float((in_hole[over_wall,2]-.06).min()))
   pos.append(p);local.append(w[:3,:3].T@(p-w[:3,3]));local_rot.append(w[:3,:3].T@rot);clearance.append(min_clear);wrists.append(w[:3,3]);steps.append(r['step']);holes.append(hp)
  pos=np.array(pos);local=np.array(local);local_rot=np.array(local_rot);clearance=np.array(clearance);wrists=np.array(wrists);steps=np.array(steps);holes=np.array(holes)
  held=np.zeros(len(arr),bool)
  if len(arr):
   obj_min=np.minimum.accumulate(pos[:,2]);wrist_min=np.minimum.accumulate(wrists[:,2])
   for i in range(30,len(arr)):
    sl=slice(i-30,i+1)
    if steps[i]-steps[i-30]!=30:continue
    rotation_span=np.max(Rotation.from_matrix(local_rot[sl]@local_rot[i-30].T).magnitude())
    held[i]=bool(clearance[sl].min()>.005 and np.max(np.std(local[sl],axis=0))<.012 and rotation_span<.15 and pos[i,2]-obj_min[i]>.035 and wrists[i,2]-wrist_min[i]>.025)
  attempts=[]
  for event in ep.get('events',[]):
   if event['event']!='takeover':continue
   hits=np.flatnonzero(steps==event['step'])
   if not len(hits):attempts.append({'step':event['step'],'outcome':'missing_observation'});continue
   k=int(hits[0]);start_k=max(0,k-1);j=k+30
   if j>=len(arr):attempts.append({'step':event['step'],'outcome':'insufficient_post_window'});continue
   target=holes[k]+np.array([0.,0.,.186]);start_dist=float(np.linalg.norm(pos[start_k]-target))
   confirmed=False;at=None
   for t in range(j,len(arr)):
    if any(x['event']=='recover' and event['step']<x['step']<=steps[t] for x in ep.get('events',[])):break
    progress=start_dist-float(np.linalg.norm(pos[t]-target))
    if held[t] and np.linalg.norm(pos[t]-pos[start_k])>.02 and progress>.015:
     confirmed=True;at=int(steps[t]);break
   attempts.append({'step':event['step'],'held_at_takeover':bool(held[start_k]),'outcome':'observed_hold_and_progress' if confirmed else 'no_confirmed_hold_and_progress','confirmation_step':at})
  row={'episode':ep['episode'],'env_seed':ep['env_seed'],'native_success':ep['native_success'],'native_score_matches_audit':bool(arr[-1]['native_success'])==bool(ep['native_success']),'observed_control_steps':len(arr),'physical_hold_reached':bool(held.any()),'first_physical_hold_step':int(steps[np.flatnonzero(held)[0]]) if held.any() else None,'software_hold_proxy':ep['stable_proxy_reached'],'handoff_attempts':attempts,'physical_post_progress_episode':any(a['outcome']=='observed_hold_and_progress' for a in attempts)}
  rows.append(row)
  np.savez_compressed(dest/f'isolated_physical_derived_ep{ep["episode"]:04d}.npz',step=steps,held_window=held,static_support_clearance_m=clearance,object_position=pos,wrist_position=wrists)
 result={'scope':'Frozen post-test physical pose audit only. Clearance uses public cuboid geometry, not force/contact labels; 0.5-second observed windows. Native success remains separate. No post-termination stability inferred. Do not use this output to tune/train subsequent candidates.','episodes':rows,'n':len(rows),'native_success':sum(e['native_success'] for e in rows),'physical_hold':sum(e['physical_hold_reached'] for e in rows),'actual_takeovers':sum(len(e['handoff_attempts']) for e in rows),'physical_post_progress':sum(e['physical_post_progress_episode'] for e in rows)}
 (dest/'isolated_physical_results.json').write_text(json.dumps(result,indent=2));output[name]=result
(outdir/'isolated_physical_summary.json').write_text(json.dumps(output,indent=2))
print(json.dumps({k:{x:v[x] for x in ['n','native_success','physical_hold','actual_takeovers','physical_post_progress']} for k,v in output.items()},indent=2))
