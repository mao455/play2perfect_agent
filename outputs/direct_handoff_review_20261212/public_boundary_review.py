from pathlib import Path
import json,numpy as np
ROOT=Path('/home/CNS2025331827/docs/play2perfect_agent');out=ROOT/'outputs/direct_handoff_review_20261212';report={}
for manifest in [ROOT/'runs/060_final_freeze_direct/protocol.json',ROOT/'runs/066_replication_freeze/protocol.json']:
 if not manifest.exists():continue
 d=json.loads(manifest.read_text())
 for name,c in d['conditions'].items():
  p=ROOT/c['run']
  if not c.get('physical_audit',False) or not (p/'process_receipt.json').exists():continue
  spec=json.loads((p/'public_spec.json').read_text());dt=spec['step_dt'];lim=np.array(spec['joint_limits_rad']);byep={};insert=0
  for line in (p/'control_journal.jsonl').open():
   r=json.loads(line)
   if r.get('event')!='issued':continue
   byep.setdefault(r['episode'],{})[r['step']]=r
   insert+=r['owner'] in ['B','connector'] and r.get('B',{}).get('stage')=='insert'
  boundaries=[];gaps=[]
  for e in json.loads((p/'episodes.json').read_text()):
   control=byep[e['episode']];last_recovery=None
   for event in e.get('events',[]):
    if event['event']=='recover':last_recovery=event['step'];continue
    if event['event']!='takeover':continue
    t=event['step'];a=np.array(control[t]['action']);prev=np.array(control[max(0,t-1)]['action'])
    qv=np.array([control[k]['qvel'] for k in range(max(0,t-6),min(e['steps'],t+37)) if k in control]);acc=np.diff(qv,axis=0)/dt
    boundaries.append({'episode':e['episode'],'step':t,'arm_target_rate_jump_max_rad_s':float(np.max(np.abs(.15*(a[:7]-prev[:7])))),'hand_desired_angle_jump_max_rad':float(np.max(np.abs(.5*(a[7:]-prev[7:])*np.diff(lim[7:],axis=1)[:,0]))),'observed_arm_velocity_peak_rad_s':float(np.max(np.abs(qv[:,:7]))),'observed_arm_acceleration_peak_rad_s2':float(np.max(np.abs(acc[:,:7]))) if len(acc) else None,'window':'six control steps before to36 after, limited by native termination'})
    if last_recovery is not None:gaps.append({'episode':e['episode'],'recovery_step':last_recovery,'next_takeover_step':t,'gap_control_steps':t-last_recovery})
  decisions=[json.loads(l) for l in (p/'decisions.jsonl').open()]
  overlaps=np.array([r.get('candidate_compute_overlap_s',0) for r in decisions]);report[c['run']]={'boundaries':boundaries,'recovery_to_next_takeover':gaps,'all_observed_retakeovers_respect_30_step_cooldown':all(x['gap_control_steps']>=30 for x in gaps) if gaps else None,'candidate_decisions':len(decisions),'positive_compute_overlap_decisions':int((overlaps>0).sum()),'mean_compute_overlap_ms':float(overlaps.mean()*1000),'insert_stage_labeled_selected_commands':int(insert),'scope':'Legal records only. Boundary statistics are descriptive, not evidence of grasp success. Stage label transitions may precede the corresponding B command by one inference block; zero insert labels means no insertion invocation, a nonzero label count is not insertion success. Empty boundary/gap denominators are unmeasured, not zero-jump success.'}
(out/'public_boundary_review.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:{'takeover_boundaries':len(v['boundaries']),'retakeover_gaps':v['recovery_to_next_takeover'],'insert_labels':v['insert_stage_labeled_selected_commands']} for k,v in report.items()},indent=2))
