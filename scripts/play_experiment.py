"""Play-only dual independent RL and receding-horizon execution; no comparisons."""
from pathlib import Path
import argparse,os,sys,json,time,hashlib,shutil,traceback,copy,collections
ROOT=Path(__file__).resolve().parents[1]
defaults=json.loads((ROOT/'configs/play_skill.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--mode',choices=['train','execute'],default='train');p.add_argument('--checkpoint')
p.add_argument('--cycles',type=int,default=0,help='Monitoring segment, 0 runs until STOP; never a skill-completion criterion')
p.add_argument('--sim-device',choices=['cpu','cuda:0'],default=defaults['sim_device'])
p.add_argument('--learner-device',choices=['cpu','cuda:0'],default=defaults['learner_device'])
p.add_argument('--policy-hz',type=int,choices=[60],default=60)
p.add_argument('--num-envs',type=int,default=None);p.add_argument('--seed',type=int,default=1301000);p.add_argument('--prefix-steps',type=int,default=defaults['prefix_steps']);p.add_argument('--episode-steps',type=int,default=defaults['episode_steps'])
p.add_argument('--isolated-cache',action=argparse.BooleanOptionalAction,default=True,help='Keep graphics/application caches under this new run only (default on)')
p.add_argument('--prefix-max-steps',type=int,default=defaults['prefix_max_steps'])
a=p.parse_args()
if a.prefix_max_steps<a.prefix_steps:p.error('prefix-max-steps must be >= prefix-steps')
if a.num_envs is None:a.num_envs=defaults['execution_num_envs'] if a.mode=='execute' else defaults['num_envs']
out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False);os.environ['TMPDIR']=str(out/'tmp');(out/'tmp').mkdir();started=time.monotonic()
if a.isolated_cache:
 for variable,directory in {'XDG_CACHE_HOME':'cache/xdg','XDG_DATA_HOME':'cache/data','XDG_CONFIG_HOME':'cache/config','CUDA_CACHE_PATH':'cache/cuda','__GL_SHADER_DISK_CACHE_PATH':'cache/nvidia'}.items():
  target=out/directory;target.mkdir(parents=True,exist_ok=True);os.environ[variable]=str(target)
def serial(v):
 if hasattr(v,'tolist'):return v.tolist()
 return str(v)
def write(n,v):
 path=out/n;temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(v,indent=2,ensure_ascii=False,default=serial));temp.replace(path)
def append(n,v):
 with (out/n).open('a') as f:f.write(json.dumps(v,ensure_ascii=False,default=serial)+'\n')
write('resolved_timebase_request.json',dict(physics_hz=120,control_hz=60,policy_hz=a.policy_hz,num_envs=a.num_envs,tactile_history_samples=24,predictive_horizon_steps=30,native_configuration_must_be_asserted_after_start=True));print('RESOLVED_TIMEBASE_REQUEST',json.dumps(dict(physics_hz=120,control_hz=60,policy_hz=a.policy_hz,num_envs=a.num_envs)),flush=True)
write('request.json',vars(a));write('skill_config.json',defaults);(out/'pid').write_text(str(os.getpid()));
for d in ['src','scripts','configs','docs/play2perfect']:shutil.copytree(ROOT/d,out/'source'/d,ignore=shutil.ignore_patterns('__pycache__','history'))
shutil.copy2(ROOT/'AGENTS.md',out/'source/AGENTS.md')
(out/'source/vendor').symlink_to(ROOT/'vendor',target_is_directory=True)
write('source_hashes.json',{str(q.relative_to(out/'source')):hashlib.sha256(q.read_bytes()).hexdigest() for q in (out/'source').rglob('*') if q.is_file() and 'vendor' not in q.relative_to(out/'source').parts})
sys.path[:0]=[str(out/'source/src'),str(ROOT/'vendor/play2perfect')]
env=None;models={};opts={};buffers={'A':[],'B':[]};planners=[];video=None;cycle=0;updates={'A':0,'B':0};error=False;states=[];dynamics=None;episode_records=[];geometry=None;learner=None;published_learner_rng=None
try:
 if a.checkpoint and not Path(a.checkpoint).is_file():raise FileNotFoundError(a.checkpoint)
 from p2p_agent.play_recording import EarlyVideo
 video=EarlyVideo(out/'skill_execution.mp4',a.num_envs)
 import faulthandler;faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=True)
 from isaaclab.app import AppLauncher
 app=AppLauncher(headless=True,enable_cameras=True,device=a.sim_device,kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=4 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
 import numpy as np,torch,imageio.v2 as imageio
 torch.set_num_threads(1);torch.manual_seed(a.seed)
 if 'cuda' in (a.sim_device+' '+a.learner_device) and not torch.cuda.is_available():raise RuntimeError('Requested CUDA device unavailable; refusing silent CPU fallback')
 from p2p_agent.play_runtime import make_play
 from p2p_agent.play_skill import SkillState,TargetAdapter,TACTILE_KEYS,HISTORY
 from p2p_agent.play_learning import TactileActorCritic,tensors,snapshot,ppo_update,AsyncLearner,restore_policy
 from p2p_agent.play_intent import sample_policy,bootstrap_value
 from p2p_agent.play_handoff import ObservedDynamics,PeriodicHandoff
 from p2p_agent.play_vision import AsyncGeometry
 from p2p_agent.play_monitor import TimingMonitor,AttemptMonitor,DT
 rng=np.random.default_rng(a.seed);gen=torch.Generator().manual_seed(a.seed)
 env=make_play(a.seed,a.num_envs,device=a.sim_device);packet=env.reset_legal(a.seed);faulthandler.dump_traceback_later(120,repeat=True);spec=env.public_spec();cal=[env.camera_parameters(i) for i in range(env.num_envs)]
 assert np.isclose(env.physics_dt,1/120) and np.isclose(env.step_dt,DT) and env.cfg.decimation==2
 timing=TimingMonitor(env.num_envs);attempts=AttemptMonitor(env.num_envs)
 assert str(env.device)==a.sim_device,(env.device,a.sim_device)
 timebase=dict(sim_device=str(env.device),learner_device=a.learner_device,actor_device='cpu',num_envs=env.num_envs,physics_hz=120,control_hz=60,decision_hz=a.policy_hz,training_hz=60,dt_s=DT,physics_per_control=2,tactile_history_samples=24,gamma=.99**(1/6),gamma_lambda=(.99*.95)**(1/6),discount_reference_s=.1,native_smoothing=str(env.cfg.action),native_delay_s=[0,DT,2*DT])
 write('timebase.json',timebase);print('TIMEBASE',json.dumps(timebase),flush=True)
 write('public_spec.json',spec);write('effective_config.json',env.cfg.to_dict());write('calibration.json',cal)
 states=[SkillState(spec,cal[i],np.random.default_rng(a.seed+i+1)) for i in range(env.num_envs)]
 for i,s in enumerate(states):s.env_uid=i;s.observe(packet,i)
 geometry=AsyncGeometry(states)
 adapters=[TargetAdapter(s.kin,s.limits) for s in states];dim=len(states[0].features())
 models={k:TactileActorCritic(dim,intent_dim=4) for k in ['A','B']};opts={k:torch.optim.Adam(m.parameters(),lr=2e-4) for k,m in models.items()};dynamics=ObservedDynamics(dim)
 prior=None
 if a.checkpoint:
  prior=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
  if prior['schema']!='play_rgb_tactile_v1' or prior['history_samples']!=HISTORY:raise ValueError('Incompatible sensor history checkpoint')
  for k in models:
   migration=restore_policy(models[k],prior['models'][k],prior['feature_dim'])
   if migration['optimizer_compatible']:opts[k].load_state_dict(prior['optimizers'][k])
   else:write('policy_migration_'+k+'.json',dict(**migration,old_feature_dim=prior['feature_dim'],new_feature_dim=dim,intent_dim=4,optimizer='reset for new parameter shapes',rollout_buffers_restored=False))
  if prior.get('observation_geometry_schema')=='unclipped_rgb_workspace_v1' and prior.get('dynamics_timing_schema')=='visual_interval_v2' and prior.get('contract',{}).get('decision_hz')==60 and prior.get('action_adapter_version')=='transverse_pad_barycenter_v4_tracking' and prior['dynamics']['net.0.weight'].shape==dynamics.state_dict()['net.0.weight'].shape:
   dynamics.load_state_dict(prior['dynamics']);dynamics.optimizer.load_state_dict(prior['dynamics_optimizer']);dynamics.transitions=prior['dynamics_transitions'];dynamics.fit_steps=prior['dynamics_fit_steps'];dynamics.error_ema=np.array(prior['dynamics_error_ema']);dynamics.object_error_window.extend(prior.get('dynamics_object_error_window',[]));dynamics.object_error_window.clear();dynamics.ready=False
  else:write('dynamics_migration.json',{'reason':'predictive input or direct-target semantics changed; rebuilding from new lawful transitions','actor_weights_preserved':True,'optimizer_restored':True,'source_decision_hz':prior.get('contract',{}).get('decision_hz'),'new_decision_hz':60,'rollout_buffers_restored':False,'gamma_conversion':'duration/.1 in advantages only'})
  gen.set_state(prior['policy_rng']);rng.bit_generator.state=prior['numpy_rng'];published_learner_rng=prior.get('learner_rng')
 if prior is not None and prior.get('exploration_timebase_version')!=2:
  with torch.no_grad():
   before=models['A'].logstd[6:].exp().clone();models['A'].logstd[6:].clamp_(max=float(np.log(.2)))
  write('hand_exploration_migration.json',dict(reason='090 env5 tick1131: thumb target released by 0.051 rad while actual wrist rose; retain external short goals and reduce independent per-tick hand jitter',old_hand_std=before.numpy(),new_hand_std=models['A'].logstd[6:].detach().exp().numpy(),commands_held=False))
 def save(name):
  value=dict(schema='play_rgb_tactile_v1',observation_geometry_schema='unclipped_rgb_workspace_v1',reward_timing_schema='loaded_relative_motion_v1',intent_context_schema='measured_hold_latch_v1',intent_dim=4,intent_low_std_scale=.4,exploration_timebase_version=2,dynamics_timing_schema='visual_interval_v2',action_adapter_version='transverse_pad_barycenter_v4_tracking',models={k:m.state_dict() for k,m in models.items()},optimizers={k:o.state_dict() for k,o in opts.items()},history_samples=HISTORY,feature_dim=dim,
    dynamics=dynamics.state_dict(),dynamics_optimizer=dynamics.optimizer.state_dict(),dynamics_transitions=dynamics.transitions,dynamics_fit_steps=dynamics.fit_steps,dynamics_error_ema=dynamics.error_ema.tolist(),dynamics_ready=dynamics.ready,dynamics_object_error_window=list(dynamics.object_error_window),
    policy_rng=gen.get_state(),learner_rng=published_learner_rng,numpy_rng=rng.bit_generator.state,cycle=cycle,optimizer_steps=updates,source_parent=a.checkpoint,
    contract={'action_target_reference':'commanded thumb/index/middle pad barycenter; xyz scales .10 .10 .06 m; 12 direct outputs','inputs':'RGB code features, q/qvel, actual actions, five normal forces with FK and time, given goal','actor_A_tactile':True,'actor_B_tactile':True,'physics_hz':120,'control_hz':60,'decision_hz':60})
  tmp=out/(name+'.tmp');torch.save(value,tmp);tmp.replace(out/name)
  # Reload at exactly the same legal input, a serialization check not an evaluation group.
  loaded=torch.load(out/name,map_location='cpu',weights_only=False);x,h,v=tensors([snapshot(states[0])]);checks={}
  for k,m in models.items():
   check=TactileActorCritic(dim,intent_dim=loaded.get('intent_dim',0));check.load_state_dict(loaded['models'][k])
   context=states[0].policy_intent if k=='A' else None
   context=None if context is None else torch.tensor(context,dtype=torch.float32)[None]
   with torch.no_grad():checks[k]=float((check(x,h,v,intent=context)[0].mean-m(x,h,v,intent=context)[0].mean).abs().max())
  write(name+'.json',{'sha256':hashlib.sha256((out/name).read_bytes()).hexdigest(),'reload_actor_max_abs_error':checks})
 save('initial.pt')
 learner=AsyncLearner(models,opts,a.seed+71,device=a.learner_device,minibatch_size=defaults['ppo_minibatch_size']) if a.mode=='train' else None
 if learner is not None and prior is not None and prior.get('learner_rng') is not None:learner.gen.set_state(prior['learner_rng'])
 versions={'A':0,'B':0};lift_saved=False;lift_followup_until=None;saved_lift_episodes=set();previous_tick_finished=None
 def publish(result):
  global published_learner_rng
  key,weights,optimizer,stat,learner_rng=result;published_learner_rng=learner_rng;models[key].load_state_dict(weights);opts[key].load_state_dict(optimizer);versions[key]+=1;updates[key]+=stat['optimizer_steps'];attempts.ppo_counts[key]+=stat['samples']
  stat.update(cycle=cycle,role=key,controls=env.control_count,wall_s=time.monotonic()-started,published_version=versions[key]);append('updates.jsonl',stat);print('UPDATE',json.dumps(stat),flush=True)
 planners=[PeriodicHandoff(models,dynamics,adapters[i]) for i in range(env.num_envs)] if a.mode=='execute' else []
 prefix_active=np.ones(env.num_envs,bool);actual_prefix_steps=np.zeros(env.num_envs,int)
 epstep=np.zeros(env.num_envs,int);epid=np.zeros(env.num_envs,int);totals=[collections.Counter() for _ in states];events=[collections.Counter() for _ in states];first=[set() for _ in states]
 maxlift=np.zeros(env.num_envs);holdsteps=np.zeros(env.num_envs,int);near=np.zeros(env.num_envs,int);validsteps=np.zeros(env.num_envs,int);contactsteps=np.zeros(env.num_envs,int)
 roles=['A' for i in range(env.num_envs)]
 write('training_allocation.json',dict(active_envs={'A':env.num_envs,'B':0},rollout_transitions_per_active_env=defaults['rollout_transitions_per_active_env'],A_update_target=min(defaults['ppo_rollout_max_transitions'],defaults['rollout_transitions_per_active_env']*env.num_envs),B_update_target=None))
 while not a.cycles or cycle<a.cycles:
  if (out/'STOP').exists():break
  tick_started=time.monotonic();between_ticks=0. if previous_tick_finished is None else tick_started-previous_tick_finished;sections={'between_ticks':between_ticks};actor_started=tick_started;obs_times=packet['time_s'].copy();obs_arrival=packet.get('packet_ready_wall_s',tick_started);physics_before=env.physics_count;control_before=env.control_count
  actor_calls=[None]*env.num_envs;inference_ticks=[None]*env.num_envs;both_candidates={};both_call_ids={};both_raw={};both_values={};both_logps={};both_context={}
  raw_actions={};frozen=[dynamics.capture(s) for s in states];saved=[snapshot(s) for s in states];warm=prefix_active.copy()
  z=np.zeros((env.num_envs,12));logps=np.zeros(env.num_envs);values=np.zeros(env.num_envs)
  for key in ['A','B']:
   ids=list(range(env.num_envs))
   if not ids:continue
   result=sample_policy(models[key],states,saved,key,warm,roles,gen,a.mode=='train');both_context[key]=result
   both_raw[key]=result['raw'];both_values[key]=result['value'];both_logps[key]=result['logp'];both_candidates[key]=result['target'];both_call_ids[key]=[f'{key}:{cycle}:{i}' for i in ids]
   for j,i in enumerate(ids):
    if roles[i]==key:
     z[i]=result['target'][j];raw_actions[i]=result['raw'][j];logps[i]=float(result['logp'][j]);values[i]=float(result['value'][j]);actor_calls[i]=both_call_ids[key][j];inference_ticks[i]=cycle
  # B receives no invented held starts. Only A is allocated in this stage.
  prefix_a={}
  if a.mode=='execute':
   for i,s in enumerate(states):
    if not warm[i]:
     _,trace=planners[i].plan(s,{k:both_candidates[k][i] for k in ['A','B']});roles[i]=planners[i].owner;z[i]=both_candidates[roles[i]][i];actor_calls[i]=both_call_ids[roles[i]][i];raw_actions[i]=both_raw[roles[i]][i];values[i]=both_values[roles[i]][i];logps[i]=both_logps[roles[i]][i]
     if trace.get('forecast') is not None:append('rollouts.jsonl',dict(cycle=cycle,env=i,episode=int(epid[i]),**trace))
  sections['actor_and_snapshot']=time.monotonic()-actor_started
  for key in ['A','B']:
   for name,elapsed in both_context[key]['timing_s'].items():sections['actor_'+key+'_'+name]=elapsed
  append('actor_decisions.jsonl',{'cycle':cycle,'observation_id':cycle,'short_goal_ids':[None if s.short_goal is None else s.short_goal['id'] for s in states],'short_conditions':np.stack([s.short_condition for s in states]),'actor_call_ids':both_call_ids,'time_s':packet['time_s'],'roles':roles,'prefix':warm.copy(),'features':np.stack([s.features() for s in states]),
      'raw_actions':raw_actions,'physical_targets':z.copy(),'logp':logps,'value':values,'optimizer_steps':updates.copy(),'policy_intents':{k:{n:v[n] for n in ['intent','active','draw','intent_logp','mean']} for k,v in both_context.items()},'actual_A_prefix_targets':prefix_a})
  if cycle%300==0 or bool(both_context['A']['draw'].any()) or np.any((epstep>=a.prefix_steps)&(epstep<a.prefix_steps+60)):
   torch.save({'schema':'play_rgb_tactile_v1','mode':a.mode,'cycle':cycle,'states':[snapshot(s) for s in states],'raw_actions':raw_actions,'prefix':warm.copy(),'optimizer_steps':updates.copy(),'policy_intents':both_context},out/f'actor_inputs_{cycle:06d}.pt')
  rewards=np.zeros(env.num_envs);term=np.zeros(env.num_envs,bool);boundary=np.zeros(env.num_envs,bool);terms=[collections.Counter() for _ in states];raw_term_series=[[] for _ in states]
  # One observation -> fresh actor invocation -> exactly one control submission.
  for control in range(1):
   command_started=time.monotonic()
   commands=[]
   for i,s in enumerate(states):
    if i in prefix_a:command=adapters[i].command_state(prefix_a[i],s)
    elif warm[i]:
     command=adapters[i].prefix(s) if epstep[i]>=60 and s.valid else np.r_[np.zeros(7),np.clip(2*(s.q[7:]-s.limits[7:,0])/np.diff(s.limits[7:],axis=1)[:,0]-1,-1,1)]
    else:command=adapters[i].command_state(z[i],s)
    commands.append(command);s.last_action=np.array(command).copy()
   assert all(t==cycle for t in inference_ticks) and all(actor_calls)
   submit_wall=time.monotonic();sections['command_mapping']=submit_wall-command_started
   append('executed_controls.jsonl',{'cycle':cycle,'observation_id':cycle,'actor_call_ids':actor_calls,'control_in_cycle':control,'control_index_before':env.control_count,'time_s':packet['time_s'],'qpos_before':packet['qpos'],'qvel_before':packet['qvel'],
      'camera_frame_before':packet['camera_frame'],'commands':np.stack(commands),'episode_ids':epid.copy(),'episode_steps_before':epstep.copy(),'roles':roles,'prefix':warm.copy()})
   step_started=time.monotonic();packet=env.step_legal(np.stack(commands));submit_wall=packet['submit_wall_s'];epstep+=1;sections['simulator_step_and_packet']=time.monotonic()-step_started;sections.update({'runtime_'+k:v for k,v in env._runtime_sections.items()});observe_started=time.monotonic()
   for i,s in enumerate(states):
    s.observe(packet,i,vision=False,visual_result=geometry.poll(i,int(packet['generation'][i])));geometry.submit(i,s,packet);s.last_action=packet.get('applied_commands',np.stack(commands))[i].copy()
    if not warm[i]:
     t=s.reward(1/60);raw_term_series[i].append(t);discount=1.;rewards[i]+=discount*sum(t.values())
     if (not lift_saved and t['early_lift']>0) or (t['first_lift']>0 and (i,int(epid[i])) not in saved_lift_episodes):
      saved_lift_episodes.add((i,int(epid[i])))
      lift_saved=True;lift_followup_until=cycle+60;save(f'first_lift_{cycle:06d}.pt')
      append('first_lift.jsonl',dict(tick=cycle,env=i,episode=int(epid[i]),terms=t,state=s.trace,preceding_control_range=[max(0,cycle-60),cycle],following_until_tick=lift_followup_until))
      imageio.imwrite(out/f'first_lift_{cycle:06d}.png',np.concatenate(list(packet['rgb'][i]),1))
     for k,val in t.items():terms[i][k]+=discount*val;totals[i][k]+=val
     near[i]+=int(s.valid and s.distances.min()<.05);validsteps[i]+=int(s.valid);holdsteps[i]+=int(s.now_hold);contactsteps[i]+=int(s.contacts.any());maxlift[i]=max(maxlift[i],s.lift if s.valid else 0.)
     for k,val in t.items():
      if val>0:events[i][k]+=1;first[i].add(k)
     if a.mode=='execute':planners[i].executed(s)
    diagnostic=attempts.update(i,s,z[i],roles[i],int(epid[i]),cycle,bool(warm[i]),delivered=bool(terms[i].get('goal_bonus',0)>0))
    append('control.jsonl',{'cycle':cycle,'env':i,'episode':int(epid[i]),'step':int(epstep[i]),'role':'executed_A_training_prefix' if i in prefix_a else 'legal_open_hand_prefix' if warm[i] else roles[i],'command':commands[i],
      'diagnostic':diagnostic,'joint_targets_rad':packet.get('joint_targets_rad',np.zeros((env.num_envs,29)))[i],'qpos':s.q,'qvel':s.qvel,'time_s':s.current_time,'camera_frame':packet['camera_frame'][i],'observation':s.trace,'force_local_N':s.history['force_local_N'][-2:],
      'tactile_sample_times_s':s.history['time_s'][-2:],'tactile_valid':s.history['valid'][-2:],'reward_terms_discounted':dict(terms[i]),'reward_terms_each_control':raw_term_series[i]})
  sections['observe_and_logs']=time.monotonic()-observe_started;learn_started=time.monotonic()
  result_times=packet['time_s'].copy()
  for i,s in enumerate(states):
   if not warm[i]:s.advance_short_goal()
  # Segment endpoints stay intact until value bootstrap is computed, including timeout.
  prefix_ready=np.array([bool(warm[i] and epstep[i]>=a.prefix_steps and adapters[i].prefix_ready(s)) for i,s in enumerate(states)])
  prefix_exhausted=warm & (epstep>=a.prefix_max_steps) & ~prefix_ready
  term=np.array([s.valid and s.center[2]<.40 for s in states]);timeout=epstep>=a.episode_steps;lost=np.array([s.age>180 for s in states]) & ((~warm)|(epstep>=180))
  boundary=term|timeout|lost|prefix_exhausted
  for key in ['A','B']:
   ids=[i for i in range(env.num_envs) if roles[i]==key and not warm[i]]
   if not ids:continue
   nxt=bootstrap_value(models[key],[states[i] for i in ids],key)
   for j,i in enumerate(ids):
    if a.mode=='train':
     buffers[key].append({'env':i,'state':saved[i],'raw':raw_actions[i],'logp':logps[i],'value':values[i],'reward':rewards[i],'next_value':float(nxt[j]),'terminated':float(term[i]),'truncated_observation_loss':bool(lost[i]),'boundary':float(boundary[i]),'duration':DT,'policy_version':versions[key],'condition':saved[i][0][130:].copy(),'intent':both_context[key]['intent'][i].copy(),'intent_active':bool(both_context[key]['active'][i]),'intent_draw':bool(both_context[key]['draw'][i]),'intent_logp':float(both_context[key]['intent_logp'][i]),'terms':dict(terms[i])})
     dynamics.record(frozen[i],z[i],states[i])
    else:dynamics.record(frozen[i],z[i],states[i],store=False)
  if cycle%6==0:video.append_data(np.concatenate([np.concatenate(list(im),1) for im in packet['rgb']],0),time_s=float(packet['time_s'][0]))
  if cycle%300==0:
   imageio.imwrite(out/f'frame_{cycle:06d}.jpg',np.concatenate([np.concatenate(list(im),1) for im in packet['rgb']],0))
   np.savez_compressed(out/f'legal_{cycle:06d}.npz',**{k:v for k,v in packet.items() if k!='tactile'},**{'tactile_'+k:v for k,v in packet['tactile'].items()},actions=np.stack(commands))
  for i in range(env.num_envs):
   if prefix_ready[i]:
    prefix_active[i]=False;actual_prefix_steps[i]=epstep[i]
    if roles[i]=='B' and states[i].z0 is not None:
     states[i].best_dist=states[i].distances.copy();states[i].best_lift=max(0.,states[i].lift);states[i].best_error=states[i].goal_error()
     if states[i].now_hold and states[i].lift>.04:states[i].ever_lift=True
    else:states[i].begin();states[i].advance_short_goal()
    append('local_starts.jsonl',{'env':i,'episode':int(epid[i]),'step':int(epstep[i]),'source':'open-hand approach plus actual A prefix' if i in prefix_a else 'executed RGB open-hand approach','boundary_kind':'training_start_not_runtime_handoff','A_delivered_held':bool(i in prefix_a and states[i].now_hold),'state':states[i].trace})
   if boundary[i]:
    attempt=attempts.finish(i,'observation_lost' if lost[i] else 'prefix_not_reached' if prefix_exhausted[i] else 'episode_end',cycle)
    row={'env':i,'episode':int(epid[i]),'role':roles[i],'steps':int(epstep[i]),'prefix_steps':int(actual_prefix_steps[i] or epstep[i]),'prefix_exhausted_without_local_start':bool(prefix_exhausted[i]),'terminated':bool(term[i]),'timeout':bool(timeout[i]),'observation_lost':bool(lost[i]),'prefix_observation_unavailable':bool(warm[i] and lost[i]),'reward_terms':dict(totals[i]),'triggered_terms':sorted(first[i]),'max_lift_proxy_m':float(maxlift[i]),'hold_control_steps':int(holdsteps[i]),'near_control_steps':int(near[i]),'valid_control_steps':int(validsteps[i]),'contact_control_steps':int(contactsteps[i]),'goals':states[i].goal_id,'contact_onsets':states[i].contact_onsets}
    episode_records.append(row);append('episodes.jsonl',row);print('EPISODE',json.dumps(row),flush=True)
  for attempt in attempts.drain_finished():append('attempts.jsonl',attempt)
  reset_ids=np.where(boundary)[0]
  if len(reset_ids):
   packet=env.reset_legal(ids=reset_ids)
   for i in reset_ids:
    epid[i]+=1;epstep[i]=0;prefix_active[i]=True;actual_prefix_steps[i]=0;states[i].reset();states[i].observe(packet,i);totals[i].clear();events[i].clear();first[i].clear();maxlift[i]=holdsteps[i]=near[i]=validsteps[i]=contactsteps[i]=0
    if a.mode=='train':roles[i]='A'
    else:planners[i].reset()
  cycle+=1
  if lift_followup_until is not None and cycle>=lift_followup_until:
   save(f'first_lift_followup_{cycle:06d}.pt');lift_followup_until=None
  if a.mode=='train':
   result=learner.poll()
   if result is not None:publish(result)
   for key in ['A','B']:
    target=min(defaults['ppo_rollout_max_transitions'],defaults['rollout_transitions_per_active_env']*max(1,roles.count(key)))
    if len(buffers[key])>=target and learner.submit(key,buffers[key][:target]):buffers[key]=buffers[key][target:]
   if cycle%120==0:
    ds=dynamics.fit(rng);append('dynamics.jsonl',ds)
   if result is not None:save('latest.pt')
  sections['learning_and_storage']=time.monotonic()-learn_started
  timing_row=dict(tick=cycle-1,observation_time_s=obs_times.tolist(),result_time_s=result_times.tolist(),inference_ticks=inference_ticks,actor_calls=actor_calls,submit_wall_s=submit_wall,observation_to_submit_s=submit_wall-obs_arrival,input_to_submit_s=submit_wall-tick_started,tick_wall_s=time.monotonic()-tick_started,physics_delta=env.physics_count-physics_before,control_delta=env.control_count-control_before,prefix=warm.tolist(),episodes=(epid-boundary.astype(int)).tolist(),sections_s=sections)
  previous_tick_finished=time.monotonic();timing_row['loop_wall_s']=timing_row['tick_wall_s']+between_ticks
  timing.record(timing_row);append('timing.jsonl',timing_row)
  if cycle%60==0:
   write('timing_summary.json',timing.summary());write('attempt_summary.json',attempts.summary(time.monotonic()-started,roles))
  if cycle%120==0:
   status={'pid':os.getpid(),'mode':a.mode,'cycle':cycle,'controls':env.control_count,'physics_samples':env.physics_count,'resets':env.reset_count,'optimizer_steps':updates,'wall_s':time.monotonic()-started,'roles':roles,'current_steps':epstep.tolist(),
     'near_steps':near.tolist(),'hold_steps':holdsteps.tolist(),'valid_steps':validsteps.tolist(),'contact_steps':contactsteps.tolist(),'max_lift_proxy_m':maxlift.tolist(),'episode_count':len(episode_records),'dynamics_ready':dynamics.ready}
   faulthandler.dump_traceback_later(120,repeat=True)
   write('heartbeat.json',status);print('HEARTBEAT',json.dumps(status),flush=True)
 if a.mode=='train':
  result=learner.finish()
  if result is not None:publish(result)
  for key in ['A','B']:
   if buffers[key]:
    assert learner.submit(key,buffers[key]);buffers[key]=[];publish(learner.finish())
 save('latest.pt')
 write('timing_summary.json',timing.summary());write('attempt_summary.json',attempts.summary(time.monotonic()-started,roles))
 for planner in planners:planner.finish()
 write('results.json',{'status':'monitoring segment finished; not a learned-skill completion claim','cycles':cycle,'optimizer_steps':updates,'complete_episodes':len(episode_records),'episode_records':episode_records,'partial_episode_steps':epstep.tolist(),'partial_reward_terms':[dict(t) for t in totals],
   'handoff_events':[p.events for p in planners],'handoff_blocked':[dict(p.blocked) for p in planners]})
except BaseException:
 error=True;(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 if learner is not None:learner.close()
 if geometry is not None:geometry.close()
 for planner in planners:planner.close()
 if video is not None:video.close()
 write('receipt.json',{'wall_s':time.monotonic()-started,'controls':0 if env is None else env.control_count,'physics_samples':0 if env is None else env.physics_count,'resets':0 if env is None else env.reset_count,'optimizer_steps':updates,'cycles':cycle,'error':error})
 sys.stdout.flush();sys.stderr.flush();os._exit(int(error))
