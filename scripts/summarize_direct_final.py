from pathlib import Path
import argparse,json,csv,hashlib
import numpy as np
from scipy.stats import beta,binomtest
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('manifest');a=p.parse_args();manifest=Path(a.manifest);d=json.loads(manifest.read_text());records={};summary={};all_rows=[]
def interval(k,n,alpha=.05):
 return [0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))]
for name,c in d['conditions'].items():
 run=ROOT/c['run'];data=json.loads((run/'results.json').read_text());es=data['episodes'];assert len(es)==d['episodes'];assert (run/'process_receipt.json').exists()
 assert [e['env_seed'] for e in es]==d['instances']
 records[name]=es;count=sum(bool(e['native_success']) for e in es)
 diag={e['episode']:{'b_ready':False,'decidable':False,'fresh':0,'command_rows':0} for e in es}
 if (run/'decisions.jsonl').exists() and c.get('physical_audit',False):
  for line in (run/'decisions.jsonl').open():
   r=json.loads(line);row=diag.get(r['episode'])
   if row is None:continue
   row['b_ready']|=r.get('B',{}).get('ready',False);rgb=r['rgb']
   row['decidable']|=rgb.get('window_unique_frames',0)>=6 and rgb['estimate_age_steps']<=6 and rgb['reference_ready'];row['fresh']+=rgb['fresh_estimate']
 for e in es:
  row={'condition':name,'episode':e['episode'],'env_seed':e['env_seed'],'native_success':bool(e['native_success']),'steps':e['steps'],'terminated':e['terminated'],'truncated':e['truncated'],'legal_hold_proxy':e.get('stable_proxy_reached'),'takeovers':e.get('takeovers'),'post_hold_progress_proxy':e.get('post_takeover_stable_progress_proxy')}
  if c.get('physical_audit',False):row.update(diag[e['episode']])
  all_rows.append(row)
 summary[name]={'native_success':count,'n':len(es),'native_rate_95CI':interval(count,len(es)),'control_steps':data['control_steps'],'resets':data['resets'],'optimizer_updates':data['optimizer_updates'],'legal_hold_episodes':sum(e.get('stable_proxy_reached',False) for e in es) if c.get('physical_audit',False) else None,'B_candidate_episodes':sum(v['b_ready'] for v in diag.values()) if c.get('physical_audit',False) else None,'geometrically_decidable_episodes':sum(v['decidable'] for v in diag.values()) if c.get('physical_audit',False) else None,'takeover_episodes':sum(e.get('takeovers',0)>0 for e in es) if c.get('physical_audit',False) else None,'takeover_attempts':sum(e.get('takeovers',0) for e in es) if c.get('physical_audit',False) else None,'post_progress_proxy_episodes':sum(e.get('post_takeover_stable_progress_proxy',False) for e in es) if c.get('physical_audit',False) else None}
pairs={}
for label,(before,after) in [('learning',d['primary_learning_comparison']),('handoff',d['primary_handoff_comparison'])]:
 b=np.array([e['native_success'] for e in records[before]],bool);a2=np.array([e['native_success'] for e in records[after]],bool)
 cells=[int((a2&b).sum()),int((a2&~b).sum()),int((~a2&b).sum()),int((~a2&~b).sum())];n=len(b);ia=interval(int(a2.sum()),n,.025);ib=interval(int(b.sum()),n,.025)
 pairs[label]={'before':before,'after':after,'cells_both_after_only_before_only_neither':cells,'difference_percentage_points':100*float(a2.mean()-b.mean()),'conservative_paired_95CI_percentage_points':[100*(ia[0]-ib[1]),100*(ia[1]-ib[0])],'two_sided_exact_McNemar_p':1. if cells[1]+cells[2]==0 else float(binomtest(cells[1],cells[1]+cells[2],.5).pvalue)}
columns=sorted(set().union(*(r.keys() for r in all_rows)))
with (manifest.parent/'per_episode.csv').open('x') as f:w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(all_rows)
result={'conditions':summary,'native_paired_comparisons':pairs,'scope':'Frozen native complete task score, no outcome filtering. Legal proxy diagnostics are not physical truth. Geometrically decidable means at least one six-fresh-estimate window with reference and age<=6, not a proof of grasp. Zero difference is not equivalence.','manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}
(manifest.parent/'native_statistics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
