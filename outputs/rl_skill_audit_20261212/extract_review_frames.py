from pathlib import Path
import cv2,numpy as np,json
p=Path('/home/CNS2025331827/docs/play2perfect_agent');d=p/'runs/031_dexterity_ppo_seed91';out=p/'outputs/rl_skill_audit_20261212'
events=[json.loads(s) for s in (d/'program_events.jsonl').read_text().splitlines()];episodes={e['episode']:e for e in json.loads((d/'episodes.json').read_text())}
rows=[]
for ep in [16,29,42,55,65,89,0]:
 h=next((e['step'] for e in events if e['episode']==ep and 'handoff' in e['trace']),None)
 last=episodes[ep]['steps']-1
 steps=sorted(set([max(0,h-60),h,min(h+60,last),last] if h is not None else [0,120,240,last]))
 cap=cv2.VideoCapture(str(d/f'episode_{ep:04d}.mp4'));tiles=[]
 for step in steps:
  raw=d/f'legal_ep{ep:04d}_step{step:04d}.npz'
  if raw.exists():
   with np.load(raw) as z:im=np.concatenate(z['rgb'][0],axis=1)[:,:,::-1]
   source='original RGB';actual=step
  else:
   actual=2*(step//2);cap.set(cv2.CAP_PROP_POS_FRAMES,step//2);ok,im=cap.read();assert ok
   source='video RGB'
  label=f'031 episode {ep} | step {actual} (0-based) | {source} | handoff {h} | final step {last}'
  tile=np.zeros((im.shape[0]+34,im.shape[1],3),np.uint8);tile[34:]=im
  cv2.putText(tile,label,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.57,(255,255,255),1,cv2.LINE_AA);tiles.append(tile)
  rows.append({'run':d.name,'episode':ep,'requested_step':step,'actual_step':actual,'source':source,'handoff':h})
 cap.release();cv2.imwrite(str(out/f'031_episode_{ep:03d}_review.jpg'),np.concatenate(tiles,axis=0))
(out/'frame_index.json').write_text(json.dumps(rows,indent=2))
print('created review sheets')
