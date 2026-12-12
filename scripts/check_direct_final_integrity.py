from pathlib import Path
import json,sys,hashlib
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];m=Path(sys.argv[1]);d=json.loads(m.read_text());bad=[];cases={}
for f,h in d['file_sha256'].items():
 if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=h:bad.append(f)
for name,c in d['conditions'].items():
 p=ROOT/c['run'];data=json.loads((p/'results.json').read_text());es=data['episodes'];v=[]
 for e in es:
  file=p/f'episode_{e["episode"]:04d}.mp4';cap=cv2.VideoCapture(str(file));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
  if count!=(e['steps']+1)//2 or (width,height)!=(1344,252):bad.append(str(file))
  v.append({'episode':e['episode'],'frames':count,'expected_frames':(e['steps']+1)//2})
 issued=completed=0
 for line in (p/'control_journal.jsonl').open():
  r=json.loads(line);issued+=r['event']=='issued';completed+=r['event']=='completed'
 if not(issued==completed==data['control_steps']):bad.append(name+': control journal count mismatch')
 t=np.load(p/'trajectory.npz');commands=len(t['action'])
 if commands!=data['control_steps']:bad.append(name+': trajectory count mismatch')
 truth_rows=None
 if c.get('physical_audit',False):
  truth_rows=initial_rows=0
  for line in (p/'isolated_physical_audit.jsonl').open():
   phase=json.loads(line).get('phase');truth_rows+=phase=='post';initial_rows+=phase=='initial'
  if truth_rows!=completed or initial_rows!=len(es):bad.append(name+': audit count mismatch')
 cases[name]={'native_episodes':len(es),'issued':issued,'completed':completed,'trajectory_commands':commands,'truth_row_count_only':truth_rows,'videos':v,'process_receipt':json.loads((p/'process_receipt.json').read_text())}
r={'frozen_files':len(d['file_sha256']),'mismatches':bad,'conditions':cases,'scope':'Integrity only. Privileged row values not read.'};(m.parent/'integrity.json').write_text(json.dumps(r,indent=2));print(json.dumps({'frozen_files':len(d['file_sha256']),'mismatches':bad,'episodes':sum(x['native_episodes'] for x in cases.values())},indent=2))
assert not bad
