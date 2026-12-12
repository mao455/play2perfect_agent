from pathlib import Path
import os,json,time,subprocess
root=Path('/home/CNS2025331827/docs/play2perfect_agent');os.chdir(root)
while not (root/'runs/068_replication_after_continuous/process_receipt.json').exists():time.sleep(5)
for name in ['067_replication_before_continuous','068_replication_after_continuous']:
 if (root/'runs'/name/'error.txt').exists():raise RuntimeError('Replication evaluation needs recovery first')
manifest=root/'runs/070_early_overlap_protocol/protocol.json';d=json.loads(manifest.read_text());env=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
for name,c in d['conditions'].items():
 p=Path(c['run']);assert not p.exists()
 cmd=['flock',str(root/'runs/simulator.lock'),'/home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python','-u',str(root/'runs/070_early_overlap_protocol/source/scripts/direct_experiment.py'),'--out',str(p),'--mode','eval','--episodes','4','--env-seed','1240000','--checkpoint',c['checkpoint'],'--action-space',c['action_space'],'--handoff',c['handoff'],'--freeze',str(manifest),'--condition',name,'--physical-audit']
 with p.with_suffix('.log').open('x') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
print('Both preregistered early-boundary probes complete. Physical truth remains unread.')
