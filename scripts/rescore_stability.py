from pathlib import Path
from collections import deque
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.kinematics import Kinematics
p=Path(sys.argv[1]);spec=json.loads((p/'public_spec.json').read_text());kin=Kinematics(spec);ep=-1;rows=[];win=deque(maxlen=6);minimum=float('inf');stable=False;first=None;maxrise=0.
for line in (p/'control_journal.jsonl').open():
 r=json.loads(line)
 if r.get('event')!='issued':continue
 if r['episode']!=ep:
  if ep>=0:rows.append({'episode':ep,'stable_v2':stable,'first_stable_step':first,'max_wrist_rise_m':maxrise})
  ep=r['episode'];win.clear();minimum=float('inf');stable=False;first=None;maxrise=0.
 w=kin.fk(np.array(r['qpos']))['iiwa14_link_7'];minimum=min(minimum,w[2,3]);maxrise=max(maxrise,w[2,3]-minimum);t=r['step'];d=r['rgb']
 if d['fresh_estimate']:
  center=np.array(d['center_rgb']);win.append((t,d['lift_proxy_m'],w[:3,:3].T@(center-w[:3,3])))
 elif t%6==0:win.clear()
 yes=(len(win)==6 and win[-1][0]-win[0][0]>=30 and d['estimate_age_steps']<=6 and t>60 and min(x[1] for x in win)>.035 and np.max(np.std([x[2] for x in win],axis=0))<.018 and w[2,3]-minimum>.025)
 if yes and not stable:first=t
 stable|=bool(yes)
if ep>=0:rows.append({'episode':ep,'stable_v2':stable,'first_stable_step':first,'max_wrist_rise_m':maxrise})
result={'metric':'v2, same legal recorded RGB geometry and encoder FK; corrected wrist reference; not ground truth','episodes':rows,'stable_v2_count':sum(r['stable_v2'] for r in rows)}
(p/'stability_rescore_v2.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
