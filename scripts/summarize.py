"""Cost ledger from completed receipts, including explicit uncertainty for interrupted runs."""
from pathlib import Path
import json,csv
root=Path(__file__).resolve().parents[1];rows=[]
for run in sorted((root/'runs').iterdir()):
 if not run.is_dir():continue
 result=run/'results.json';failure=run/'failure_cost.json';interrupted=run/'interruption_receipt.json';startup=run/'startup_failure.json'
 receipt=result if result.exists() else failure if failure.exists() else interrupted if interrupted.exists() else startup if startup.exists() else None
 if receipt is None:continue
 d=json.loads(receipt.read_text())
 lo=d.get('control_steps',d.get('control_steps_lower_bound',0));hi=d.get('control_steps',d.get('control_steps_upper_bound',lo))
 episodes=[e for e in d.get('episodes',[]) if isinstance(e,dict) and ('native_success' in e or 'success' in e)]
 if not episodes and (run/'episodes.json').exists():
  episodes=[e for e in json.loads((run/'episodes.json').read_text()) if 'native_success' in e or 'success' in e]
 process=run/'process_receipt.json'
 process_wall=json.loads(process.read_text()).get('wall_s_through_storage') if process.exists() else None
 successes=sum(bool(e.get('native_success',e.get('success',[False])[0])) for e in episodes)
 rows.append({'run':run.name,'receipt':receipt.name,'control_steps_min':lo,'control_steps_max':hi,
 'physics_steps_observed_known':d.get('physics_steps_observed',0),'resets':d.get('resets',d.get('reset_calls',0)),'optimizer_updates':d.get('optimizer_updates',d.get('updates',0)),
 'wall_s_known':process_wall if process_wall is not None else d.get('wall_s',d.get('wall_s_lower_bound',0)),'wall_includes_storage':process_wall is not None,'complete_episodes':len(episodes) if episodes else d.get('completed_episodes',0),
 'native_successes':successes,'has_error':failure.exists() or startup.exists(),'has_interruption':interrupted.exists() or (run/'STOP').exists()})
out=root/'runs'/'ledger.csv'
if rows:
 with out.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
totals={k:sum(row[k] for row in rows) for k in ['control_steps_min','control_steps_max','physics_steps_observed_known','resets','optimizer_updates','wall_s_known','complete_episodes','native_successes']}
totals['episode_scope']='Only rows with native_success/success fields count as environment episodes; offline RGB audit rows are excluded.'
totals['physics_scope']='Only explicitly recorded physics steps are summed; startup/internal reset physics may be unmeasured.'
totals['scope']='Receipted runs only; excludes currently running work. Wall seconds summed process receipts, not exclusive GPU hours. Some receipts exclude final file compression.'
(root/'runs'/'cost_totals.json').write_text(json.dumps(totals,indent=2))
print(json.dumps(totals,indent=2))
