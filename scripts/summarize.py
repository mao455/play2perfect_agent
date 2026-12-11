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
 episodes=d.get('episodes',[])
 successes=sum(bool(e.get('native_success',e.get('success',[False])[0])) for e in episodes)
 rows.append({'run':run.name,'receipt':receipt.name,'control_steps_min':lo,'control_steps_max':hi,
 'resets':d.get('resets',d.get('reset_calls',0)),'optimizer_updates':d.get('optimizer_updates',d.get('updates',0)),
 'wall_s_known':d.get('wall_s',d.get('wall_s_lower_bound',0)),'complete_episodes':len(episodes) if episodes else d.get('completed_episodes',0),
 'native_successes':successes,'has_error':failure.exists(),'has_interruption':interrupted.exists() or (run/'STOP').exists()})
out=root/'runs'/'ledger.csv'
if rows:
 with out.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
totals={k:sum(row[k] for row in rows) for k in ['control_steps_min','control_steps_max','resets','optimizer_updates','wall_s_known','complete_episodes','native_successes']}
totals['scope']='Receipted runs only; excludes currently running work. Wall seconds summed process receipts, not exclusive GPU hours. Some receipts exclude final file compression.'
(root/'runs'/'cost_totals.json').write_text(json.dumps(totals,indent=2))
print(json.dumps(totals,indent=2))
