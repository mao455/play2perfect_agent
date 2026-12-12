#!/usr/bin/env python3
raise SystemExit("Historical batch automation disabled by current Play request; see docs/play2perfect/BUILD.md")
from pathlib import Path
import argparse,subprocess,json,os,time
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
p=argparse.ArgumentParser();p.add_argument('manifest');a=p.parse_args();manifest=Path(a.manifest).resolve();d=json.loads(manifest.read_text());log=[]
for name,c in d['conditions'].items():
 out=Path(c['run']);assert not out.exists(),'Never overwrite an attempt'
 if 'legacy_condition' in c:cmd=['eval/run','--out',str(out),'--condition',c['legacy_condition'],'--episodes',str(d['episodes']),'--env-seed',str(d['env_seed'])]
 else:cmd=['scripts/run-direct','--out',str(out),'--mode','eval','--episodes',str(d['episodes']),'--env-seed',str(d['env_seed']),'--checkpoint',c['checkpoint'],'--action-space',c['action_space'],'--handoff',c['handoff'],'--freeze',str(manifest),'--condition',name,'--physical-audit']
 start=time.monotonic()
 with out.with_suffix('.log').open('x') as f:proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 row={'condition':name,'run':str(out),'returncode':proc.returncode,'queue_wall_s':time.monotonic()-start};log.append(row);(manifest.parent/'queue_receipts.json').write_text(json.dumps(log,indent=2))
 if proc.returncode:raise RuntimeError('Failed condition retained; diagnose before unchanged recovery: '+name)
 result=json.loads((out/'results.json').read_text());assert len(result['episodes'])==d['episodes'],'Incomplete native denominator'
print('All frozen conditions completed. Privileged audit has not been read.')
