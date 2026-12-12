from pathlib import Path
import json,csv,hashlib
import numpy as np
from scipy.stats import beta,binomtest
ROOT=Path('/home/CNS2025331827/docs/play2perfect_agent');m=ROOT/'runs/066_replication_freeze/protocol.json';d=json.loads(m.read_text());rows=[];conditions={};results={}
def ci(k,n,alpha=.05):return [0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))]
for name,c in d['conditions'].items():
 p=ROOT/c['run'];r=json.loads((p/'results.json').read_text());es=r['episodes'];assert len(es)==32 and [e['env_seed'] for e in es]==d['instances'];results[name]=es
 k=sum(e['native_success'] for e in es);conditions[name]={'success':k,'n':len(es),'rate_95CI':ci(k,len(es)),'control_steps':r['control_steps'],'resets':r['resets'],'legal_hold_proxy':sum(e['stable_proxy_reached'] for e in es),'takeovers':sum(e['takeovers'] for e in es),'post_progress_proxy':sum(e['post_takeover_stable_progress_proxy'] for e in es)}
 for e in es:rows.append({'condition':name,**{k:e[k] for k in ['episode','env_seed','steps','native_success','terminated','truncated','stable_proxy_reached','takeovers','post_takeover_stable_progress_proxy']}})
b=np.array([e['native_success'] for e in results['before_replication']],bool);a=np.array([e['native_success'] for e in results['after_replication']],bool);cells=[int((a&b).sum()),int((a&~b).sum()),int((~a&b).sum()),int((~a&~b).sum())];ia=ci(int(a.sum()),32,.025);ib=ci(int(b.sum()),32,.025)
r={'conditions':conditions,'paired_cells_both_after_only_before_only_neither':cells,'difference_percentage_points':100*float(a.mean()-b.mean()),'conservative_paired_95CI_percentage_points':[100*(ia[0]-ib[1]),100*(ia[1]-ib[0])],'two_sided_exact_McNemar_p':1. if cells[1]+cells[2]==0 else float(binomtest(cells[1],cells[1]+cells[2],.5).pvalue),'scope':'New confirmation instances; independent RL seed104, fixed shared supervised initialization. No selection of a winning seed and no pooling to hide failures.'}
with (m.parent/'per_episode.csv').open('x') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(m.parent/'native_statistics.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
