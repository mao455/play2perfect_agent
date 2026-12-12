from pathlib import Path
import argparse,json,hashlib,shutil,subprocess,time
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--trained-run',default='runs/054_synergy_pinch_ppo_s103');p.add_argument('--episodes',type=int,default=32);p.add_argument('--env-seed',type=int,default=1220000);a=p.parse_args()
trained=ROOT/a.trained_run;result=json.loads((trained/'results.json').read_text())
assert result['completed_requested_batch'] and result['decisions']==8192 and result['optimizer_updates']>0
assert (trained/'process_receipt.json').exists() and not (trained/'error.txt').exists()
for run in ['055_synergy_after_cont_dev8','056_recovery_regression']:
 assert (ROOT/'runs'/run/'process_receipt.json').exists(), 'Required development check missing: '+run
 assert not (ROOT/'runs'/run/'error.txt').exists(), 'Required development check failed: '+run
out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
conditions={
 'before_continuous':{'checkpoint':str((trained/'before.pt').relative_to(ROOT)),'action_space':'cartesian_synergy','handoff':'continuous','run':'runs/061_final_before_continuous','physical_audit':True},
 'after_continuous':{'checkpoint':str((trained/'after.pt').relative_to(ROOT)),'action_space':'cartesian_synergy','handoff':'continuous','run':'runs/062_final_after_continuous','physical_audit':True},
 'after_fixed':{'checkpoint':str((trained/'after.pt').relative_to(ROOT)),'action_space':'cartesian_synergy','handoff':'fixed','run':'runs/063_final_after_fixed','physical_audit':True},
 'legacy_full':{'legacy_condition':'full_learned','run':'runs/064_final_legacy_full','physical_audit':False}}
paths=list((ROOT/'src').rglob('*.py'))+[ROOT/p for p in ['scripts/direct_experiment.py','scripts/run-direct','scripts/learn_dexterity.py','scripts/run-dexterity','eval/run']]
paths +=[p for p in (ROOT/'vendor').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc']
paths +=[trained/'before.pt',trained/'after.pt',ROOT/'eval/run']
paths +=[ROOT/'runs/014_ppo_recovered_continue/after.pt',ROOT/'runs/031_dexterity_ppo_seed91/after.pt',ROOT/'runs/034_final_freeze/protocol.json']
hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
protocol={'created_unix_s':time.time(),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'private':True,'task':'Play2Perfect Tight-Insertion three RGB plus proprioception','episodes':a.episodes,'env_seed':a.env_seed,'instances':list(range(a.env_seed,a.env_seed+a.episodes)),'asset_instances':1,'conditions':conditions,'evaluation_reward':'comotion','primary_learning_comparison':['before_continuous','after_continuous'],'primary_handoff_comparison':['after_fixed','after_continuous'],'statistics':'Success/total; exact 95% Clopper-Pearson; paired four cells and percentage-point difference; two-sided exact McNemar. Conservative paired 95% difference interval from Bonferroni-adjusted marginal exact intervals. No optional stopping or checkpoint selection from these tests.','sample_size_rationale':'32 paired native instances per condition, matching previous study scale. Zero-success upper 95% bound is about10.9%; six one-direction discordant pairs (~18.75pp) can yield exact p=.03125. Designed to detect substantial improvements, not equivalence or small effects. Fixed before tests.','secondary_metrics':['physical hold reached','legal region reached','B candidate calculable','actual takeovers','post-takeover observed holding and object progress toward B pre-insertion reference','occlusion and insufficient post-termination windows','command/joint velocity changes at boundary'],'physical_audit_boundary':'Separate readonly truth file; only after complete code/checkpoint freeze, no training or candidate selection; audit reader refuses until all conditions completed. Legacy condition is native task-score reference, without extra physical trace.','failure_policy':'Count all native attempts including early terminations. Startup before first explicit reset/control may be retried unchanged in a new directory with failure cost retained. Mid-episode failures count as failed assigned instances; remaining instances require separate unchanged continuation, no silent replacement.','file_sha256':hashes,'analysis_file_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'scripts').glob('*.py') if p.is_file()}}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False))
for folder in ['src','scripts']:shutil.copytree(ROOT/folder,out/'source'/folder,ignore=shutil.ignore_patterns('__pycache__'))
(out/'source/vendor').symlink_to(ROOT/'vendor',target_is_directory=True)
for name in ['AGENTS.md','docs/play2perfect/METHODS.md','docs/play2perfect/EVALUATION.md','docs/play2perfect/OBSERVATIONS.md','docs/play2perfect/TASKS.md']:dest=out/'guidance'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
print(str(out/'protocol.json'))
