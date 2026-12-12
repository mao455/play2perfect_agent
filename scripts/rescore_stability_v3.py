from pathlib import Path
from collections import deque
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.kinematics import Kinematics
p=Path(sys.argv[1]);spec=json.loads((p/'public_spec.json').read_text());kin=Kinematics(spec);ep=-1;rows=[];win=deque(maxlen=6);minimum=float('inf');stable=False;proof=False;first=None
for line in (p/'control_journal.jsonl').open():
 r=json.loads(line)
 if r.get('event')!='issued':continue
 if r['episode']!=ep:
  if ep>=0:rows.append({'episode':ep,'stable_v3':stable,'first_stable_step':first})
  ep=r['episode'];win.clear();minimum=float('inf');stable=False;proof=False;first=None
 w=kin.fk(np.array(r['qpos']))['iiwa14_link_7'];minimum=min(minimum,w[2,3]);t=r['step'];d=r['rgb'];lift=d['lift_proxy_m'];age=d['estimate_age_steps']
 if d['fresh_estimate']:
  center=np.array(d['center_rgb']);win.append((t,lift,w[:3,:3].T@(center-w[:3,3]),w[:3,3].copy(),center))
 elif t%6==0:win.clear()
 if age>30 or lift<.015:proof=False
 if len(win)==6 and age==0:
  a,b=win[0],win[-1]
  if b[0]-a[0]>=30 and b[4][2]-a[4][2]>.015 and b[3][2]-a[3][2]>.010 and b[1]-a[1]>.015 and np.linalg.norm(b[2]-a[2])<.012:proof=True
 yes=(proof and len(win)==6 and win[-1][0]-win[0][0]>=30 and age<=6 and t>60 and min(x[1] for x in win)>.035 and np.max(np.std([x[2] for x in win],axis=0))<.018 and w[2,3]-minimum>.025)
 if yes and not stable:first=t
 stable|=bool(yes)
if ep>=0:rows.append({'episode':ep,'stable_v3':stable,'first_stable_step':first})
result={'metric':'v3 legal co-motion gate, not physical truth; unchanged originals','episodes':rows,'stable_v3_count':sum(r['stable_v3'] for r in rows)}
(p/'stability_rescore_v3.json').write_text(json.dumps(result,indent=2));print(json.dumps({'run':p.name,'stable':result['stable_v3_count'],'episodes':len(rows)},indent=2))
