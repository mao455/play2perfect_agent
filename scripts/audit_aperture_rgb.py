"""Offline development diagnostic; only stored RGB, public calibration and encoders."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np,imageio.v2 as imageio
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.vision import three_view_calibration
from p2p_agent.aperture import estimate_aperture,stereo_aperture_candidates
from p2p_agent.kinematics import Kinematics
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--out',required=True);args=p.parse_args()
r=Path(args.run);out=Path(args.out);out.mkdir(exist_ok=False);start=time.monotonic()
c=json.loads((r/'camera_initial.json').read_text());spec=json.loads((r/'public_spec.json').read_text());kin=Kinematics(spec)
qs={}
for x in map(json.loads,(r/'control_journal.jsonl').read_text().splitlines()):
 if x['event']=='issued' and x['episode_step']<120:qs[(x['episode'],x['episode_step'])]=np.array(x['qpos'])
rows=[]
for ep in range(16):
 video=r/f'episode_{ep:04d}.mp4'
 if not video.exists():continue
 v=imageio.get_reader(video);tracks=[];monos=[]
 for t in range(0,120,12):
  if (ep,t) not in qs:break
  images=np.split(v.get_data(t//2),3,axis=1);cc=three_view_calibration(c,spec,kin.fk(qs[(ep,t)]))
  m=estimate_aperture(images,cc)
  if m is not None:monos.append({'t':t,**m})
  for cand in stereo_aperture_candidates(images,cc):tracks.append({'t':t,**cand})
 clusters=[]
 for cand in tracks:
  group=[x for x in tracks if np.linalg.norm(x['opening_center']-cand['opening_center'])<.008]
  if len({x['t'] for x in group})>=3:clusters.append({'center':np.median([x['opening_center'] for x in group],axis=0),'n_times':len({x['t'] for x in group})})
 row={'episode':ep,'monocular':monos,'stable_stereo':clusters};rows.append(row)
 print(ep,'mono',len(monos),'stable_stereo',len(clusters),flush=True)
 v.close()
(out/'results.json').write_text(json.dumps({'source':str(r.resolve()),'input':'lossy RGB videos plus exact issued qpos, public camera calibration','environment_control_steps':0,'wall_s':time.monotonic()-start,'episodes':rows},indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x)))
