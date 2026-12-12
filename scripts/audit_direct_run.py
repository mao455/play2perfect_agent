from pathlib import Path
import argparse,json,collections,hashlib
import numpy as np
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();run=Path(a.run);rows=collections.defaultdict(lambda:{'steps':0,'fresh_geometry':0,'stable_steps':0,'owners':collections.Counter(),'arm_delta_max':0.,'hand_delta_rad_max':0.,'qvel_max':0.,'camera_nonincreasing':0})
last={};camera={}
for line in (run/'control_journal.jsonl').open():
 r=json.loads(line)
 if r.get('event')!='issued':continue
 ep=r['episode'];x=rows[ep];x['steps']+=1;x['fresh_geometry']+=r['rgb']['fresh_estimate'];x['stable_steps']+=r['rgb']['stable_proxy'];x['owners'][r['owner']]+=1;x['qvel_max']=max(x['qvel_max'],max(abs(v) for v in r['qvel']))
 act=np.array(r['action']);frame=np.array(r['camera_frame'])
 if ep in camera:x['camera_nonincreasing']+=int(np.any(frame<=camera[ep]))
 if ep in last:
  x['arm_delta_max']=max(x['arm_delta_max'],float(np.max(np.abs(act[:7]-last[ep][:7]))))
 last[ep]=act;camera[ep]=frame
 for k in ['candidate_A','candidate_B','action']:
  assert len(r[k])==29 and np.isfinite(r[k]).all() and max(abs(z) for z in r[k])<=1.000001
out={'run':str(run),'scope':'Legal records only, not physical grasp truth. Fresh geometry count is distinct estimator source frames, not held decisions.','episodes':dict(rows)}
(run/'legal_trace_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
