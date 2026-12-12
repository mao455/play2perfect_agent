from pathlib import Path
import os,json,time,subprocess
ROOT=Path('/home/CNS2025331827/docs/play2perfect_agent');os.chdir(ROOT)
plan=json.loads((ROOT/'outputs/direct_handoff_review_20261212/replication_plan.json').read_text())
while not (ROOT/'runs/064_final_legacy_full/process_receipt.json').exists():time.sleep(5)
for name in ['061_final_before_continuous','062_final_after_continuous','063_final_after_fixed','064_final_legacy_full']:
 p=ROOT/'runs'/name
 if (p/'error.txt').exists() or not (p/'results.json').exists():raise RuntimeError('Primary frozen evaluation failed; diagnose first')
 if len(json.loads((p/'results.json').read_text())['episodes'])!=32:raise RuntimeError('Primary denominator incomplete')
out=ROOT/'runs/065_independent_synergy_pinch_s104';assert not out.exists()
env=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
cmd=['flock',str(ROOT/'runs/simulator.lock'),'/home/CNS2025331827/docs/bc+rl_RSS/.venv_isaacsim/bin/python','-u',str(ROOT/plan['source']/'scripts/direct_experiment.py'),'--out',str(out),'--mode','train','--decisions',str(plan['decisions']),'--env-seed',str(plan['training_environment_seed']),'--train-seed',str(plan['training_seed']),'--checkpoint',str(ROOT/plan['initial_checkpoint']),'--action-space',plan['action_space'],'--reward',plan['reward']]
with out.with_suffix('.log').open('x') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
print('Independent training complete. Await a new confirmation freeze; physical truth remains embargoed.')
