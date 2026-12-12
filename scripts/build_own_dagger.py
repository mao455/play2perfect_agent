"""New lawful program labels on already executed direct-policy trajectories.
No new simulator interaction; no author expert or privileged teacher.
"""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import imageio.v2 as imageio
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from p2p_agent.baseline import VisualGrasp
from p2p_agent.cartesian import CartesianAdapter
run=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
spec=json.loads((run/'public_spec.json').read_text());cal=json.loads((run/'camera_initial.json').read_text());teacher=VisualGrasp(spec,cal,variant='visual_v7');adapter=CartesianAdapter(teacher.kin,spec['joint_limits_rad'])
decisions={(r['episode'],r['step']):r for r in map(json.loads,(run/'decisions.jsonl').read_text().splitlines())};ep=-1;reader=None;xx=[];yy=[];weights=[];episodes=[];steps=[];previous=None;controls=0;compressed_estimator_frames=0;raw_estimator_frames=0
for line in (run/'control_journal.jsonl').open():
 r=json.loads(line)
 if r.get('event')!='issued':continue
 controls+=1
 if r['episode']!=ep:
  if reader is not None:reader.close()
  ep=r['episode'];teacher.reset();reader=imageio.get_reader(run/f'episode_{ep:04d}.mp4');previous=None
 t=r['step']
 if t%2==0:im=reader.get_data(t//2);images=np.stack([im[:,i*448:(i+1)*448] for i in range(3)])
 raw=run/f'legal_ep{ep:04d}_step{t:04d}.npz'
 if raw.exists():images=np.load(raw)['rgb'][0]
 if t%12==0:
  if raw.exists():raw_estimator_frames+=1
  else:compressed_estimator_frames+=1
 packet={'qpos':np.array(r['qpos'],dtype=np.float32)[None],'qvel':np.array(r['qvel'],dtype=np.float32)[None],'rgb':images[None]}
 label=teacher.act(packet)[0]
 if (ep,t) in decisions:
  d=decisions[ep,t];feature=np.array(d['features'],dtype=np.float32)
  if len(feature)!=131:raise ValueError('Expected Cartesian source feature contract')
  xx.append(feature);yy.append(adapter.label(label,packet['qpos'][0]));weights.append(6*(1+4*(t<60)+3*(previous is not None and np.max(np.abs(label-previous))>.1)));episodes.append(ep);steps.append(t);previous=label.copy()
if reader is not None:reader.close()
np.savez_compressed(out/'data.npz',features=np.stack(xx),actions=np.stack(yy),weights=weights,episode=episodes,step=steps)
(out/'results.json').write_text(json.dumps({'source_run':str(run),'new_environment_steps':0,'source_control_steps':controls,'labeled_decisions':len(xx),'raw_estimator_frames':raw_estimator_frames,'compressed_estimator_frames':compressed_estimator_frames,'wall_s':time.monotonic()-start,'source_journal_sha256':hashlib.sha256((run/'control_journal.jsonl').read_bytes()).hexdigest(),'scope':'Self-program DAgger-style labels only, no environment execution of these labels. Expert called on actual qpos/RGB history; RGB estimates every 12 control steps coincide with even video frames, so no future frame is used. Video compression is a data limitation. These development instances now enter training and cannot be subsequent independent evaluation.'},indent=2));print((out/'results.json').read_text())
