from pathlib import Path
import json,csv
from scipy.stats import beta,binomtest
root=Path(__file__).resolve().parents[1]
a=root/'runs/016_initial_dev16/results.json';b=root/'runs/016_learned_dev16/results.json'
if not a.exists() or not b.exists():raise SystemExit('Both complete result files required')
pre=json.loads(a.read_text())['episodes'];post=json.loads(b.read_text())['episodes']
assert len(pre)==len(post)==16
cells={'both_success':0,'learned_only':0,'initial_only':0,'both_failure':0};rows=[]
for x,y in zip(pre,post):
 assert x['env_seed']==y['env_seed']
 u=bool(x['native_success']);v=bool(y['native_success'])
 k='both_success' if u and v else 'learned_only' if v else 'initial_only' if u else 'both_failure'
 cells[k]+=1;rows.append({'seed':x['env_seed'],'initial_success':int(u),'learned_success':int(v),
  'initial_steps':x['steps'],'learned_steps':y['steps'],
  'initial_visual_lift_proxy':x['rgb_max_lift_proxy_m'],'learned_visual_lift_proxy':y['rgb_max_lift_proxy_m']})
def cp(k,n,alpha=.05):
 return [0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),
         1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))]
w,l=cells['learned_only'],cells['initial_only'];wl=cp(w,16,.025);ll=cp(l,16,.025)
result={'stage':'independent development paired comparison, not final test','n':16,'cells':cells,
 'initial_successes':sum(r['initial_success'] for r in rows),'learned_successes':sum(r['learned_success'] for r in rows),
 'initial_rate_CI95':cp(sum(r['initial_success'] for r in rows),16),
 'learned_rate_CI95':cp(sum(r['learned_success'] for r in rows),16),
 'difference_pp':100*(w-l)/16,'conservative_paired_CI95_pp':[100*(wl[0]-ll[1]),100*(wl[1]-ll[0])],
 'mcnemar_two_sided_exact_p':float(binomtest(w,w+l,.5).pvalue) if w+l else 1.,
 'local_metric_warning':'visual lift proxy is exploratory, not a native success or validated physical grasp label'}
out=root/'runs/016_paired_development'
(out/'comparison.json').write_text(json.dumps(result,indent=2))
with (out/'paired.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
print(json.dumps(result,indent=2))
