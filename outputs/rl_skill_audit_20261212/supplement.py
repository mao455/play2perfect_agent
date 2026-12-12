from pathlib import Path
import sys,json,collections,hashlib,csv
import numpy as np,torch
P=Path('/home/CNS2025331827/docs/play2perfect_agent');D=P/'runs/031_dexterity_ppo_seed91';O=P/'outputs/rl_skill_audit_20261212'
sys.path.insert(0,str(D/'source/src'))
from p2p_agent.dexterity_learning import ActorCritic
from p2p_agent.kinematics import Kinematics

def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
torch.set_num_threads(2)
tr=dict(np.load(D/'trajectory.npz'));idx=dict(np.load(O/'counts/031_dexterity_ppo_seed91_derived_control_index.npz'));decs=lines(D/'decisions.jsonl');act=lines(D/'skill_activity.jsonl');events=lines(D/'program_events.jsonl');diag=lines(D/'diagnostics.jsonl')
groups=list(csv.DictReader((O/'counts/031_dexterity_ppo_seed91_decisions.csv').open()))
m=ActorCritic(130);means=np.zeros((8192,29),np.float32);checks=[]
for start in range(0,8192,512):
 f=D/('before.pt' if start==0 else f'checkpoint_{start:06d}.pt');m.load_state_dict(torch.load(f,map_location='cpu',weights_only=False)['model']);x=torch.tensor(np.array([d['features'] for d in decs[start:start+512]]),dtype=torch.float32)
 with torch.no_grad():
  dist=m.distribution(x);means[start:start+512]=dist.mean.numpy();lp=dist.log_prob(torch.tensor(np.array([d['raw_action'] for d in decs[start:start+512]]),dtype=torch.float32)).sum(-1).numpy()
 checks.append(float(np.max(np.abs(lp-np.array([d['logp'] for d in decs[start:start+512]])))))
control_decision=np.concatenate([np.full(int(g['controls']),i) for i,g in enumerate(groups)])
active=idx['active'];base=tr['base_action'];raw=tr['raw_residual'];mean=means[control_decision]
noise_only=np.clip(base+.6*np.tanh(raw-mean),-1,1);mean_only=np.clip(base+.6*np.tanh(mean),-1,1)
norm=np.linalg.norm(tr['action']-noise_only,axis=1);md=np.linalg.norm(mean_only-base,axis=1)
summary={'origin':'本次从既有记录补算，同状态单步代数反事实，不是双轨迹因果对照','active_commands':int(active.sum()),'active_commands_before_first_actor_update':int(np.sum(active&(control_decision<1536))),'active_commands_with_nonzero_current_mean_effect':int(np.sum(active&(md>1e-7))),'active_commands_changed_vs_same_noise_zero_actor_mean':int(np.sum(active&(norm>1e-7))),'logp_reconstruction_max_abs_error':max(checks),'active_decisions_with_valid_geometry_at_sampling':sum(a['active'] and d['features'][128]>0 for a,d in zip(act,decs)),'active_decisions_sampling_stage':dict(collections.Counter(('carry' if d['features'][125] else 'insert' if d['features'][126] else 'lift' if d['features'][110] else 'other') for a,d in zip(act,decs) if a['active']))}
kin=Kinematics(json.loads((D/'public_spec.json').read_text()));samples=[]
for ep in [16,29,65,89]:
 h=next(e['step'] for e in events if e['episode']==ep and 'handoff' in e['trace']);es=np.flatnonzero(tr['episode']==ep);hidx=es[h];last=es[-1];w0=kin.fk(tr['qpos'][hidx].astype(float))['iiwa14_link_7'];w1=kin.fk(tr['qpos'][last].astype(float))['iiwa14_link_7'];ds=[e for e in diag if e['episode']==ep and e['program'].get('stage')=='carry'];aa=es[active[es]]
 samples.append({'episode':ep,'handoff_step':h,'last_pre_action_step':int(tr['step'][last]),'wrist_displacement_m':float(np.linalg.norm(w1[:3,3]-w0[:3,3])),'joint_displacement_L2_rad':float(np.linalg.norm(tr['qpos'][last]-tr['qpos'][hidx])),'hand_displacement_L2_rad':float(np.linalg.norm(tr['qpos'][last,7:]-tr['qpos'][hidx,7:])),'active_commands':len(aa),'action_residual_L2_mean':float(np.linalg.norm(tr['action'][aa]-base[aa],axis=1).mean()),'first_trace_control_step':ds[0]['step']-1,'last_trace_control_step':ds[-1]['step']-1,'target_distance_first_m':ds[0]['program']['distance'],'target_distance_last_m':ds[-1]['program']['distance'],'target_angle_first_rad':ds[0]['program']['rotation'],'target_angle_last_rad':ds[-1]['program']['rotation']})
summary['representative_traces']=samples
summary['checkpoint_parameter_continuation']={}
for a,b in [('011_ppo_revised_reward/after.pt','014_ppo_recovered_continue/before.pt')]:
 x=torch.load(P/'runs'/a,map_location='cpu',weights_only=False);y=torch.load(P/'runs'/b,map_location='cpu',weights_only=False);summary['checkpoint_parameter_continuation'][a+' -> '+b]=all(torch.equal(v,y['model'][k]) for k,v in x['model'].items());summary['011_after_checkpoint_keys']=list(x)
summary['checkpoint_hashes']={str(p.relative_to(P)):hashlib.sha256(p.read_bytes()).hexdigest() for pre in ['006','011','014','021','031'] for d in (P/'runs').glob(pre+'*') if d.is_dir() for p in d.glob('*.pt') if p.name in ['before.pt','after.pt','checkpoint_000512.pt']}
(O/'supplement.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n');print(json.dumps(summary,indent=2,ensure_ascii=False))
