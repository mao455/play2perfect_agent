#!/usr/bin/env python3
"""Post-hoc, read-only replay of existing skill/action records. No simulator or training."""
from pathlib import Path
import argparse,collections,csv,hashlib,json,sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def js(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x] if p.exists() else []
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(a):return {'n':len(a),'median':float(np.median(a)),'min':float(np.min(a)),'max':float(np.max(a))} if len(a) else {'n':0}
def writecsv(p,rows):
 if not rows:return
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def audit_run(run,out):
 d=ROOT/'runs'/run;request=js(d/'request.json');result=js(d/'results.json');tr={k:v for k,v in np.load(d/'trajectory.npz').items()};events=lines(d/'program_events.jsonl');act=lines(d/'skill_activity.jsonl');dec=lines(d/'decisions.jsonl')
 n=len(tr['step']);assert n==result['control_steps'];assert len(tr['episode'])==n
 # Events are written whenever program.stage changes. On the carry handoff trace.stage
 # still says lift, because super().act builds it before CompleteInsertion changes stage.
 stages=np.full(n,'unknown',dtype='<U16');idx={(int(ep),int(s)):i for i,(ep,s) in enumerate(zip(tr['episode'],tr['step']))}
 evmap={(e['episode'],e['step']):e['trace'] for e in events}
 cur='approach';last_ep=-1
 if events:
  for i,(ep,s) in enumerate(zip(tr['episode'],tr['step'])):
   if ep!=last_ep:cur='approach';last_ep=ep
   e=evmap.get((int(ep),int(s)))
   if e is not None:
    cur='carry' if 'handoff' in e else ('approach' if e['stage']=='unobserved' else e['stage'])
   stages[i]=cur
 groups=[];counter=0
 for ep in np.unique(tr['episode']):
  ii=np.flatnonzero(tr['episode']==ep);assert np.array_equal(tr['step'][ii],np.arange(len(ii)))
  for j in range(0,len(ii),6):
   ids=ii[j:j+6];active=bool(np.isin(stages[ids],['carry','insert']).any()) if act else True
   if act:
    assert act[counter]['decision']==counter and act[counter]['active']==active
    assert act[counter]['stage']==stages[ids[-1]],(counter,act[counter],stages[ids[-1]])
   if dec:
    assert dec[counter]['decision']==counter
    assert np.allclose(tr['raw_residual'][ids],dec[counter]['raw_action'],atol=1e-7)
   groups.append({'decision':counter,'episode':int(ep),'first_step':int(tr['step'][ids[0]]),'last_step':int(tr['step'][ids[-1]]),'start_stage':str(stages[ids[0]]),'end_stage':str(stages[ids[-1]]),'active':active,'controls':len(ids)})
   counter+=1
 assert counter==result['decisions']
 active_steps=np.isin(stages,['carry','insert']) if act else np.ones(n,bool)
 diff=np.linalg.norm(tr['action']-tr['base_action'],axis=1);changed=diff>1e-7
 if act:
  recalculated=np.clip(tr['base_action'][active_steps]+.6*np.tanh(tr['raw_residual'][active_steps]),-1,1)
 else:
  spec=js(d/'public_spec.json');recalculated=tr['base_action'].copy();z=np.tanh(tr['raw_residual']);recalculated[:,:7]+=.6*z[:,:7]
  for i,name in enumerate(spec['joint_names'][7:],7):
   for k,finger in enumerate(['thumb','index','middle','ring','pinky']):
    if finger in name and any(v in name for v in ['FE','PIP','DIP','IP']):recalculated[:,i]+=.35*z[:,7+k]
  recalculated=np.clip(recalculated,-1,1)
 error=float(np.max(np.abs(recalculated-tr['action'][active_steps])))
 assert error<1e-6,error
 stage_rows=[]
 for st in ['approach','close','lift','carry','insert','retract','unknown']:
  gd=[g for g in groups if g['end_stage']==st];ns=int(np.sum(stages==st))
  if not gd and not ns and st not in ('insert','retract'):continue
  na=sum(g['active'] for g in gd)
  stage_rows.append({'run':run,'stage_at_decision_end':st,'decisions':len(gd),'active_decisions':na,'decisions_percent_total':100*len(gd)/counter,'active_percent_total':100*na/counter,'active_percent_within_stage':100*na/len(gd) if gd else None,'episodes_ever_in_stage':len(np.unique(tr['episode'][stages==st])),'control_steps':ns,'changed_commands':int(np.sum(changed & (stages==st)))})
 eps=[];completed={e['episode']:e for e in result['episodes']}
 for ep in np.unique(tr['episode']):
  ii=np.flatnonzero(tr['episode']==ep);aa=ii[active_steps[ii]];gg=[g for g in groups if g['episode']==int(ep)];first=int(tr['step'][aa[0]]) if len(aa) else None
  eps.append({'run':run,'episode':int(ep),'complete':int(ep) in completed,'steps':len(ii),'decisions':len(gg),'active_decisions':sum(g['active'] for g in gg),'active_control_steps':len(aa),'first_active_step_zero_based':first,'remaining_no_subgoal_reset_s':(601-first)/60 if first is not None else None,'last_active_step':int(tr['step'][aa[-1]]) if len(aa) else None,'changed_skill_commands':int(changed[aa].sum()),'terminated':completed.get(int(ep),{}).get('terminated'),'truncated':completed.get(int(ep),{}).get('truncated')})
 ae=[e for e in eps if e['active_decisions']]
 summary={'run':run,'origin':'本次从既有记录补算','control_steps':n,'decisions':counter,'active_decisions':sum(g['active'] for g in groups),'active_decision_percent':100*sum(g['active'] for g in groups)/counter,'active_control_steps':int(active_steps.sum()),'active_control_percent':100*active_steps.mean(),'changed_active_commands_gt_1e7':int((changed&active_steps).sum()),'changed_active_commands_exact':int(((diff>0)&active_steps).sum()),'action_recomposition_max_abs_error':error,'episodes_countable':len(eps),'complete_episodes':len(completed),'partial_episodes':len(eps)-len(completed),'active_episodes':len(ae),'never_active_episodes':len(eps)-len(ae),'first_active_step':stats([e['first_active_step_zero_based'] for e in ae]),'remaining_no_subgoal_reset_s':stats([e['remaining_no_subgoal_reset_s'] for e in ae]),'active_decisions_per_active_episode':stats([e['active_decisions'] for e in ae]),'active_controls_per_active_episode':stats([e['active_control_steps'] for e in ae]),'phase_statistics_exact':bool(events),'stage_rows':stage_rows,'native_timeout_remaining_caveat':'Nominal remaining from reset only; per-step native timer/subgoal reset was not logged. Native timeout is reset by subgoal success.'}
 if act:
  changes=[g for g in groups if g['start_stage']!=g['end_stage']];summary['cross_stage_decisions']=dict(collections.Counter(g['start_stage']+'->'+g['end_stage'] for g in changes));summary['active_on_start_nonactive_stage']=sum(g['active'] and g['start_stage'] not in ('carry','insert') for g in groups)
  # Reproduce policy RNG consumption + shuffle indices only, without PPO updates.
  rng=torch.Generator().manual_seed(request['train_seed']);batchrows=[];counts=[]
  for i in range(counter):
   torch.randn(29,generator=rng)
   if (i+1)%512==0:
    mask=torch.tensor([g['active'] for g in groups[i-511:i+1]])
    cs=[]
    for epoch in range(4):
     order=torch.randperm(512,generator=rng)
     cs.extend(int(mask[ids].sum()) for ids in order.split(128))
    counts.extend(cs);batchrows.append({'through_decision':i+1,'active_unique_decisions':int(mask.sum()),'actor_minibatches':sum(c>0 for c in cs),'actor_sample_exposures':sum(cs),'critic_sample_exposures':2048})
  updates=lines(d/'updates.jsonl');assert len(updates)==len(batchrows)
  for b,u in zip(batchrows,updates):assert b['active_unique_decisions']==u['active_decisions'] and b['actor_minibatches']==u['actor_minibatches_with_active_actions']
  final=torch.load(d/'after.pt',map_location='cpu',weights_only=False);assert torch.equal(final['policy_rng_state'],rng.get_state())
  summary['ppo']={'unique_actor_samples':int(sum(g['active'] for g in groups)),'actor_sample_exposures':sum(counts),'critic_sample_exposures':counter*4,'optimizer_minibatches':len(counts),'actor_minibatches':sum(c>0 for c in counts),'critic_only_minibatches':sum(c==0 for c in counts),'rng_replay_matches_after_checkpoint':True}
  writecsv(out/f'{run}_ppo_batches.csv',batchrows)
 writecsv(out/f'{run}_decisions.csv',groups);writecsv(out/f'{run}_episodes.csv',eps);writecsv(out/f'{run}_stages.csv',stage_rows)
 np.savez_compressed(out/f'{run}_derived_control_index.npz',stage=stages,episode=tr['episode'],step=tr['step'],active=active_steps,action_delta_L2=diff)
 return summary

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(2)
 protocol=js(ROOT/'runs/034_final_freeze/protocol.json');assert all(sha(ROOT/k)==v for k,v in protocol['file_sha256'].items());assert all(sha(ROOT/i['path'])==i['sha256'] for i in protocol['checkpoints'].values())
 names=['011_ppo_revised_reward','014_ppo_recovered_continue','021_independent_grasp_seed73','031_dexterity_ppo_seed91']
 data=[audit_run(n,out) for n in names]
 (out/'coverage.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
 manifest={}
 for name in names:
  d=ROOT/'runs'/name
  for p in d.iterdir():
   if p.suffix in ('.json','.jsonl','.pt','.npz') and not p.name.startswith('legal_'):manifest[str(p.relative_to(ROOT))]=sha(p)
  for p in (d/'source').rglob('*.py'):manifest[str(p.relative_to(ROOT))]=sha(p)
 (out/'input_hashes.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(data,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
