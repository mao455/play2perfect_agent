"""Play-only dual independent RL and receding-horizon execution; no comparisons."""
from pathlib import Path
import argparse,os,sys,json,time,hashlib,shutil,traceback,copy,collections
ROOT=Path(__file__).resolve().parents[1]
defaults=json.loads((ROOT/'configs/play_skill.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--mode',choices=['train','execute'],default='train');p.add_argument('--checkpoint')
p.add_argument('--cycles',type=int,default=0,help='Monitoring segment, 0 runs until STOP; never a skill-completion criterion')
p.add_argument('--num-envs',type=int,default=None);p.add_argument('--seed',type=int,default=1301000);p.add_argument('--prefix-steps',type=int,default=defaults['prefix_steps']);p.add_argument('--episode-steps',type=int,default=defaults['episode_steps'])
a=p.parse_args()
if a.num_envs is None:a.num_envs=defaults['execution_num_envs'] if a.mode=='execute' else defaults['num_envs']
out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False);os.environ['TMPDIR']=str(out/'tmp');(out/'tmp').mkdir();started=time.monotonic()
def serial(v):
 if hasattr(v,'tolist'):return v.tolist()
 return str(v)
def write(n,v):(out/n).write_text(json.dumps(v,indent=2,ensure_ascii=False,default=serial))
def append(n,v):
 with (out/n).open('a') as f:f.write(json.dumps(v,ensure_ascii=False,default=serial)+'\n')
write('request.json',vars(a));write('skill_config.json',defaults);(out/'pid').write_text(str(os.getpid()));
for d in ['src','scripts','configs','docs/play2perfect']:shutil.copytree(ROOT/d,out/'source'/d,ignore=shutil.ignore_patterns('__pycache__','history'))
(out/'source/vendor').symlink_to(ROOT/'vendor',target_is_directory=True)
write('source_hashes.json',{str(q.relative_to(out/'source')):hashlib.sha256(q.read_bytes()).hexdigest() for q in (out/'source').rglob('*') if q.is_file() and 'vendor' not in q.relative_to(out/'source').parts})
sys.path[:0]=[str(out/'source/src'),str(ROOT/'vendor/play2perfect')]
env=None;models={};opts={};buffers={'A':[],'B':[]};planners=[];video=None;cycle=0;updates={'A':0,'B':0};error=False;states=[];dynamics=None;episode_records=[]
try:
 import faulthandler;faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=True)
 from isaaclab.app import AppLauncher
 app=AppLauncher(headless=True,enable_cameras=True,device='cpu',kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=4 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
 import numpy as np,torch,imageio.v2 as imageio
 torch.set_num_threads(2);torch.manual_seed(a.seed)
 from p2p_agent.play_runtime import make_play
 from p2p_agent.play_skill import SkillState,TargetAdapter,TACTILE_KEYS,HISTORY
 from p2p_agent.play_learning import TactileActorCritic,tensors,snapshot,ppo_update
 from p2p_agent.play_handoff import ObservedDynamics,PeriodicHandoff
 rng=np.random.default_rng(a.seed);gen=torch.Generator().manual_seed(a.seed)
 env=make_play(a.seed,a.num_envs);packet=env.reset_legal(a.seed);faulthandler.cancel_dump_traceback_later();spec=env.public_spec();cal=[env.camera_parameters(i) for i in range(env.num_envs)]
 write('public_spec.json',spec);write('effective_config.json',env.cfg.to_dict());write('calibration.json',cal)
 states=[SkillState(spec,cal[i],np.random.default_rng(a.seed+i+1)) for i in range(env.num_envs)]
 for i,s in enumerate(states):s.observe(packet,i)
 adapters=[TargetAdapter(s.kin,s.limits) for s in states];dim=len(states[0].features())
 models={k:TactileActorCritic(dim) for k in ['A','B']};opts={k:torch.optim.Adam(m.parameters(),lr=2e-4) for k,m in models.items()};dynamics=ObservedDynamics(dim)
 prior=None
 if a.checkpoint:
  prior=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
  if prior['schema']!='play_rgb_tactile_v1' or prior['history_samples']!=HISTORY:raise ValueError('Incompatible sensor history checkpoint')
  for k in models:models[k].load_state_dict(prior['models'][k]);opts[k].load_state_dict(prior['optimizers'][k])
  if prior.get('action_adapter_version')=='pad_barycenter_v2' and prior['dynamics']['net.0.weight'].shape==dynamics.state_dict()['net.0.weight'].shape:
   dynamics.load_state_dict(prior['dynamics']);dynamics.optimizer.load_state_dict(prior['dynamics_optimizer']);dynamics.transitions=prior['dynamics_transitions'];dynamics.fit_steps=prior['dynamics_fit_steps'];dynamics.error_ema=np.array(prior['dynamics_error_ema']);dynamics.object_error_window.extend(prior.get('dynamics_object_error_window',[]));dynamics.refresh_ready()
  else:write('dynamics_migration.json',{'reason':'predictive input or direct-target semantics changed; rebuilding from new lawful transitions','actor_weights_preserved':True})
  gen.set_state(prior['policy_rng']);rng.bit_generator.state=prior['numpy_rng']
 def save(name):
  value=dict(schema='play_rgb_tactile_v1',action_adapter_version='pad_barycenter_v2',models={k:m.state_dict() for k,m in models.items()},optimizers={k:o.state_dict() for k,o in opts.items()},history_samples=HISTORY,feature_dim=dim,
    dynamics=dynamics.state_dict(),dynamics_optimizer=dynamics.optimizer.state_dict(),dynamics_transitions=dynamics.transitions,dynamics_fit_steps=dynamics.fit_steps,dynamics_error_ema=dynamics.error_ema.tolist(),dynamics_ready=dynamics.ready,dynamics_object_error_window=list(dynamics.object_error_window),
    policy_rng=gen.get_state(),numpy_rng=rng.bit_generator.state,cycle=cycle,optimizer_steps=updates,source_parent=a.checkpoint,
    contract={'action_target_reference':'commanded thumb/index/middle pad barycenter; xyz scales .10 .10 .06 m; 12 direct outputs','inputs':'RGB code features, q/qvel, actual actions, five normal forces with FK and time, given goal','actor_A_tactile':True,'actor_B_tactile':True,'physics_hz':120,'control_hz':60,'decision_hz':10})
  tmp=out/(name+'.tmp');torch.save(value,tmp);tmp.replace(out/name)
  # Reload at exactly the same legal input, a serialization check not an evaluation group.
  loaded=torch.load(out/name,map_location='cpu',weights_only=False);x,h,v=tensors([snapshot(states[0])]);checks={}
  for k,m in models.items():
   check=TactileActorCritic(dim);check.load_state_dict(loaded['models'][k])
   with torch.no_grad():checks[k]=float((check(x,h,v)[0].mean-m(x,h,v)[0].mean).abs().max())
  write(name+'.json',{'sha256':hashlib.sha256((out/name).read_bytes()).hexdigest(),'reload_actor_max_abs_error':checks})
 save('initial.pt')
 planners=[PeriodicHandoff(models,dynamics,adapters[i]) for i in range(env.num_envs)] if a.mode=='execute' else []
 epstep=np.zeros(env.num_envs,int);epid=np.zeros(env.num_envs,int);totals=[collections.Counter() for _ in states];events=[collections.Counter() for _ in states];first=[set() for _ in states]
 maxlift=np.zeros(env.num_envs);holdsteps=np.zeros(env.num_envs,int);near=np.zeros(env.num_envs,int);validsteps=np.zeros(env.num_envs,int);contactsteps=np.zeros(env.num_envs,int)
 roles=['A' if i%2==0 else 'B' for i in range(env.num_envs)]
 video=imageio.get_writer(out/'skill_execution.mp4',fps=10,macro_block_size=1)
 while not a.cycles or cycle<a.cycles:
  if (out/'STOP').exists():break
  raw_actions={};frozen=[copy.deepcopy(s) for s in states];saved=[snapshot(s) for s in states];warm=epstep<a.prefix_steps
  z=np.zeros((env.num_envs,12));logps=np.zeros(env.num_envs);values=np.zeros(env.num_envs)
  for key in ['A','B']:
   if a.mode!='train':continue
   ids=[i for i in range(env.num_envs) if roles[i]==key and not warm[i]]
   if not ids:continue
   x,h,v=tensors([saved[i] for i in ids])
   with torch.no_grad():
    dist,value=models[key](x,h,v);raw=dist.mean+(dist.stddev*torch.randn(dist.mean.shape,generator=gen) if a.mode=='train' else 0);lp=dist.log_prob(raw).sum(-1)
   for j,i in enumerate(ids):z[i]=torch.tanh(raw[j]).numpy();raw_actions[i]=raw[j].numpy();logps[i]=float(lp[j]);values[i]=float(value[j])
  # B's local starts include actual closed-loop A execution, never a state teleport.
  prefix_a={}
  if a.mode=='train':
   ids=[i for i in range(env.num_envs) if roles[i]=='B' and warm[i] and epstep[i]>=max(60,a.prefix_steps-120)]
   if ids:
    for i in ids:
     if states[i].z0 is None:states[i].begin()
    x,h,v=tensors([snapshot(states[i]) for i in ids])
    with torch.no_grad():da,_=models['A'](x,h,v)
    for j,i in enumerate(ids):prefix_a[i]=torch.tanh(da.mean[j]).numpy()
  if a.mode=='execute':
   for i,s in enumerate(states):
    if not warm[i]:
     z[i],trace=planners[i].plan(s);roles[i]=planners[i].owner;raw_actions[i]=trace[roles[i]][0]['raw_action'];values[i]=trace[roles[i]][0]['value'];append('rollouts.jsonl',dict(cycle=cycle,env=i,episode=int(epid[i]),**trace))
  append('actor_decisions.jsonl',{'cycle':cycle,'time_s':packet['time_s'],'roles':roles,'prefix':warm.copy(),'features':np.stack([s.features() for s in states]),
      'raw_actions':raw_actions,'physical_targets':z.copy(),'logp':logps,'value':values,'optimizer_steps':updates.copy(),'actual_A_prefix_targets':prefix_a})
  if cycle%50==0:
   torch.save({'schema':'play_rgb_tactile_v1','mode':a.mode,'cycle':cycle,'states':[snapshot(s) for s in states],'raw_actions':raw_actions,'prefix':warm.copy(),'optimizer_steps':updates.copy()},out/f'actor_inputs_{cycle:06d}.pt')
  rewards=np.zeros(env.num_envs);term=np.zeros(env.num_envs,bool);boundary=np.zeros(env.num_envs,bool);terms=[collections.Counter() for _ in states];raw_term_series=[[] for _ in states]
  # All 12 physics samples are ingested during these six real feedback steps.
  for control in range(6):
   commands=[]
   for i,s in enumerate(states):
    if i in prefix_a:command=adapters[i].command_state(prefix_a[i],s)
    elif warm[i]:
     command=adapters[i].prefix(s) if epstep[i]>=60 and s.valid else np.r_[np.zeros(7),np.clip(2*(s.q[7:]-s.limits[7:,0])/np.diff(s.limits[7:],axis=1)[:,0]-1,-1,1)]
    else:command=adapters[i].command_state(z[i],s)
    commands.append(command);s.last_action=np.array(command).copy()
   append('executed_controls.jsonl',{'cycle':cycle,'control_in_cycle':control,'control_index_before':env.control_count,'time_s':packet['time_s'],'qpos_before':packet['qpos'],'qvel_before':packet['qvel'],
      'camera_frame_before':packet['camera_frame'],'commands':np.stack(commands),'episode_ids':epid.copy(),'episode_steps_before':epstep.copy(),'roles':roles,'prefix':warm.copy()})
   packet=env.step_legal(np.stack(commands));epstep+=1
   for i,s in enumerate(states):
    s.observe(packet,i,vision=(control==5 or warm[i] and epstep[i]%6==0))
    if not warm[i]:
     t=s.reward(1/60);raw_term_series[i].append(t);discount=.99**(control/6);rewards[i]+=discount*sum(t.values())
     for k,val in t.items():terms[i][k]+=discount*val;totals[i][k]+=val
     near[i]+=int(s.valid and s.distances.min()<.05);validsteps[i]+=int(s.valid);holdsteps[i]+=int(s.now_hold);contactsteps[i]+=int(s.contacts.any());maxlift[i]=max(maxlift[i],s.lift if s.valid else 0.)
     for k,val in t.items():
      if val>0:events[i][k]+=1;first[i].add(k)
     if a.mode=='execute':planners[i].executed(s)
    if control==5:append('control.jsonl',{'cycle':cycle,'env':i,'episode':int(epid[i]),'step':int(epstep[i]),'role':'executed_A_training_prefix' if i in prefix_a else 'legal_open_hand_prefix' if warm[i] else roles[i],'command':commands[i],
      'qpos':s.q,'qvel':s.qvel,'time_s':s.current_time,'camera_frame':packet['camera_frame'][i],'observation':s.trace,'force_local_N':s.history['force_local_N'][-12:],
      'tactile_sample_times_s':s.history['time_s'][-12:],'tactile_valid':s.history['valid'][-12:],'reward_terms_discounted':dict(terms[i]),'reward_terms_each_control':raw_term_series[i]})
  # Segment endpoints stay intact until value bootstrap is computed, including timeout.
  term=np.array([s.valid and s.center[2]<.40 for s in states]);timeout=epstep>=a.episode_steps;lost=(epstep>a.prefix_steps)&np.array([s.age>180 for s in states])
  boundary=term|timeout|lost
  for key in ['A','B']:
   ids=[i for i in range(env.num_envs) if roles[i]==key and not warm[i]]
   if not ids:continue
   x,h,v=tensors([snapshot(states[i]) for i in ids])
   with torch.no_grad():_,nxt=models[key](x,h,v)
   for j,i in enumerate(ids):
    if a.mode=='train':
     buffers[key].append({'env':i,'state':saved[i],'raw':raw_actions[i],'logp':logps[i],'value':values[i],'reward':rewards[i],'next_value':float(nxt[j]),'terminated':float(term[i] or lost[i]),'boundary':float(boundary[i]),'duration':.1,'terms':dict(terms[i])})
     dynamics.record(frozen[i],z[i],states[i])
    else:dynamics.record(frozen[i],z[i],states[i],store=False)
  if cycle%5==0:video.append_data(np.concatenate([np.concatenate(list(im),1) for im in packet['rgb']],0))
  if cycle%50==0:
   imageio.imwrite(out/f'frame_{cycle:06d}.jpg',np.concatenate([np.concatenate(list(im),1) for im in packet['rgb']],0))
   np.savez_compressed(out/f'legal_{cycle:06d}.npz',**{k:v for k,v in packet.items() if k!='tactile'},**{'tactile_'+k:v for k,v in packet['tactile'].items()},actions=np.stack(commands))
  for i in range(env.num_envs):
   if warm[i] and epstep[i]>=a.prefix_steps:
    if roles[i]=='B' and states[i].z0 is not None:
     states[i].best_dist=states[i].distances.copy();states[i].best_lift=max(0.,states[i].lift);states[i].best_error=states[i].goal_error()
     if states[i].now_hold and states[i].lift>.04:states[i].ever_lift=True
    else:states[i].begin()
    append('local_starts.jsonl',{'env':i,'episode':int(epid[i]),'step':int(epstep[i]),'source':'open-hand approach plus actual A prefix' if i in prefix_a else 'executed RGB open-hand approach','boundary_kind':'training_start_not_runtime_handoff','A_delivered_held':bool(i in prefix_a and states[i].now_hold),'state':states[i].trace})
   if boundary[i]:
    row={'env':i,'episode':int(epid[i]),'role':roles[i],'steps':int(epstep[i]),'prefix_steps':a.prefix_steps,'terminated':bool(term[i]),'timeout':bool(timeout[i]),'observation_lost':bool(lost[i]),'reward_terms':dict(totals[i]),'triggered_terms':sorted(first[i]),'max_lift_proxy_m':float(maxlift[i]),'hold_control_steps':int(holdsteps[i]),'near_control_steps':int(near[i]),'valid_control_steps':int(validsteps[i]),'contact_control_steps':int(contactsteps[i]),'goals':states[i].goal_id,'contact_onsets':states[i].contact_onsets}
    episode_records.append(row);append('episodes.jsonl',row);print('EPISODE',json.dumps(row),flush=True)
  reset_ids=np.where(boundary)[0]
  if len(reset_ids):
   packet=env.reset_legal(ids=reset_ids)
   for i in reset_ids:
    epid[i]+=1;epstep[i]=0;states[i].reset();states[i].observe(packet,i);totals[i].clear();events[i].clear();first[i].clear();maxlift[i]=holdsteps[i]=near[i]=validsteps[i]=contactsteps[i]=0
    if a.mode=='train':roles[i]='A' if (int(epid[i])+i)%2==0 else 'B'
    else:planners[i].reset()
  cycle+=1
  if a.mode=='train':
   changed=False
   for key in ['A','B']:
    if len(buffers[key])>=256:
     stat=ppo_update(models[key],opts[key],buffers[key],gen);updates[key]+=stat['optimizer_steps'];buffers[key]=[];stat.update(cycle=cycle,role=key,controls=env.control_count,wall_s=time.monotonic()-started);append('updates.jsonl',stat);print('UPDATE',json.dumps(stat),flush=True);changed=True
   if cycle%20==0:
    ds=dynamics.fit(rng);append('dynamics.jsonl',ds)
   if changed:save('latest.pt')
  if cycle%20==0:
   status={'pid':os.getpid(),'mode':a.mode,'cycle':cycle,'controls':env.control_count,'physics_samples':env.physics_count,'resets':env.reset_count,'optimizer_steps':updates,'wall_s':time.monotonic()-started,'roles':roles,'current_steps':epstep.tolist(),
     'near_steps':near.tolist(),'hold_steps':holdsteps.tolist(),'valid_steps':validsteps.tolist(),'contact_steps':contactsteps.tolist(),'max_lift_proxy_m':maxlift.tolist(),'episode_count':len(episode_records),'dynamics_ready':dynamics.ready}
   write('heartbeat.json',status);print('HEARTBEAT',json.dumps(status),flush=True)
 if a.mode=='train':
  for key in ['A','B']:
   if buffers[key]:
    stat=ppo_update(models[key],opts[key],buffers[key],gen);updates[key]+=stat['optimizer_steps'];append('updates.jsonl',dict(role=key,cycle=cycle,**stat));buffers[key]=[]
 save('latest.pt')
 for planner in planners:planner.finish()
 write('results.json',{'status':'monitoring segment finished; not a learned-skill completion claim','cycles':cycle,'optimizer_steps':updates,'complete_episodes':len(episode_records),'episode_records':episode_records,'partial_episode_steps':epstep.tolist(),'partial_reward_terms':[dict(t) for t in totals],
   'handoff_events':[p.events for p in planners],'handoff_blocked':[dict(p.blocked) for p in planners]})
except BaseException:
 error=True;(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 for planner in planners:planner.close()
 if video is not None:video.close()
 write('receipt.json',{'wall_s':time.monotonic()-started,'controls':0 if env is None else env.control_count,'physics_samples':0 if env is None else env.physics_count,'resets':0 if env is None else env.reset_count,'optimizer_steps':updates,'cycles':cycle,'error':error})
 sys.stdout.flush();sys.stderr.flush();os._exit(int(error))
