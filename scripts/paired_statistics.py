"""Predeclared paired binary-success statistics; complete runs and all pairs required."""
from pathlib import Path
import json,csv,argparse
from scipy.stats import beta,binomtest
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--initial',default=str(ROOT/'runs/016_initial_dev16/results.json'))
p.add_argument('--learned',default=str(ROOT/'runs/016_learned_dev16/results.json'))
p.add_argument('--out',default=str(ROOT/'runs/016_paired_development'))
p.add_argument('--expected-n',type=int,default=16)
p.add_argument('--stage',default='independent development paired comparison, not final test')
a=p.parse_args();before=json.loads(Path(a.initial).read_text());after=json.loads(Path(a.learned).read_text())
pre=before['episodes'];post=after['episodes'];n=a.expected_n
assert len(pre)==len(post)==n and n>0
assert before.get('completed_requested_batch',True) and after.get('completed_requested_batch',True)
cells={'both_success':0,'learned_only':0,'initial_only':0,'both_failure':0};rows=[]
for x,y in zip(pre,post):
    assert x['env_seed']==y['env_seed']
    u=bool(x['native_success']);v=bool(y['native_success'])
    k='both_success' if u and v else 'learned_only' if v else 'initial_only' if u else 'both_failure'
    cells[k]+=1
    rows.append({'seed':x['env_seed'],'initial_success':int(u),'learned_success':int(v),'initial_steps':x['steps'],'learned_steps':y['steps'],'initial_visual_lift_proxy':x.get('rgb_max_lift_proxy_m'),'learned_visual_lift_proxy':y.get('rgb_max_lift_proxy_m')})
def cp(k,n,alpha=.05):
    return [0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))]
w,l=cells['learned_only'],cells['initial_only'];wc=cp(w,n,.025);lc=cp(l,n,.025)
u=sum(r['initial_success'] for r in rows);v=sum(r['learned_success'] for r in rows)
result={'stage':a.stage,'n':n,'cells':cells,'initial_successes':u,'learned_successes':v,'initial_rate_CI95':cp(u,n),'learned_rate_CI95':cp(v,n),'difference_pp':100*(w-l)/n,'conservative_paired_CI95_pp':[100*(wc[0]-lc[1]),100*(wc[1]-lc[0])],'mcnemar_two_sided_exact_p':float(binomtest(w,w+l,.5).pvalue) if w+l else 1.,'local_metric_warning':'visual lift proxy is exploratory, not a native success or validated physical grasp label','inputs':{'initial':str(Path(a.initial).resolve()),'learned':str(Path(a.learned).resolve())},'interval_method':'Clopper-Pearson rates; Bonferroni bounds on paired discordant multinomial cell probabilities; not an equivalence claim'}
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
(out/'comparison.json').write_text(json.dumps(result,indent=2))
with (out/'paired.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
print(json.dumps(result,indent=2))
