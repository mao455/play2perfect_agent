from pathlib import Path
import json,time,os
root=Path('/home/CNS2025331827/docs/play2perfect_agent');rows=[]
def read(p):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {}
for name in ['061_final_before_continuous','062_final_after_continuous','063_final_after_fixed','064_final_legacy_full','065_independent_synergy_pinch_s104','067_replication_before_continuous','068_replication_after_continuous','071_early_contact_probe','072_early_time_probe']:
 p=root/'runs'/name
 if not p.exists():rows.append({'name':name,'state':'waiting'});continue
 data=read(p/'results.json');h=read(p/'heartbeat.json');receipt=read(p/'process_receipt.json');e=read(p/'episodes.json');e=e if isinstance(e,list) else []
 state='error' if (p/'error.txt').exists() else 'complete' if receipt else 'running'
 last=p/'control_journal.jsonl';age=time.time()-(last if last.exists() else p/'request.json').stat().st_mtime
 rows.append({'name':name,'state':state,'episodes':len(e),'native_success':sum(bool(x['native_success']) for x in e),'control_steps':receipt.get('control_steps',h.get('control_steps',0)),'decisions':data.get('decisions',h.get('decisions',0)),'updates':receipt.get('optimizer_updates',h.get('updates',0)),'no_control_update_s':round(age,1)})
print(json.dumps({'rows':rows,'primary_done':all(r['state']=='complete' for r in rows[:4]),'all_done':all(r['state']=='complete' for r in rows),'needs_inspection':any(r['state']=='error' or (r['state']=='running' and r.get('no_control_update_s',0)>900) for r in rows)},ensure_ascii=False))
