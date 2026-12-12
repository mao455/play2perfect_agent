"""Native runs for separate own-program data, direct PPO, and frozen handoff eval."""
from pathlib import Path
import argparse,os,sys,json,time,hashlib,shutil,traceback
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--mode',choices=['collect','train','eval'],required=True)
p.add_argument('--episodes',type=int,default=16);p.add_argument('--decisions',type=int,default=8192);p.add_argument('--env-seed',type=int,default=1200000);p.add_argument('--train-seed',type=int,default=101);p.add_argument('--checkpoint');p.add_argument('--handoff',choices=['none','fixed','continuous'],default='none')
p.add_argument('--action-space',choices=['native','cartesian','cartesian_synergy'],default='native')
p.add_argument('--warmup-steps',type=int,default=0)
p.add_argument('--reward',choices=['comotion','pinch'],default='comotion')
p.add_argument('--freeze');p.add_argument('--condition');p.add_argument('--physical-audit',action='store_true')
args=p.parse_args();out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
def write(n,v):(out/n).write_text(json.dumps(v,indent=2,ensure_ascii=False,default=str))
write('request.json',vars(args));(out/'pid').write_text(str(os.getpid()))
for folder in ['src','scripts']:shutil.copytree(ROOT/folder,out/'source'/folder,ignore=shutil.ignore_patterns('__pycache__'))
(out/'source/vendor').symlink_to(ROOT/'vendor',target_is_directory=True)
write('source_provenance.json',{'files':{str(x.relative_to(out/'source')):hashlib.sha256(x.read_bytes()).hexdigest() for x in (out/'source').rglob('*') if x.is_file() and 'vendor' not in x.relative_to(out/'source').parts}})
sys.path[:0]=[str(out/'source/src'),str(ROOT/'vendor/play2perfect')]
env=None;video=None;updates=0;decision=0;ep=0;episode_steps=0;records=[];buffer=[];data=[];traj=[];error=False;model=None;actor_decisions=0;pool=None
try:
 from p2p_agent.frozen_audit import verify
 verify(args,ROOT)
 physics_logger=None
 if args.physical_audit:
  from p2p_agent.frozen_audit import PhysicalRecorder
  physics_logger=PhysicalRecorder(out/'isolated_physical_audit.jsonl')
 import faulthandler;faulthandler.enable();faulthandler.dump_traceback_later(120,repeat=True)
 from isaaclab.app import AppLauncher
 app=AppLauncher(headless=True,enable_cameras=True,device='cpu',kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=4 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
 import numpy as np,torch,imageio.v2 as imageio
 torch.set_num_threads(2)
 from p2p_agent.runtime import make_env
 from p2p_agent.direct import Tracker,DirectActorCritic,TransportB,Handoff
 from p2p_agent.baseline import VisualGrasp
 from p2p_agent.learning import ppo_update
 env=make_env(args.env_seed);packet=env.reset_legal(args.env_seed);faulthandler.cancel_dump_traceback_later()
 def packet_clock():
  value=getattr(env.sim,'current_time',None)
  clocks=[]
  for camera in env.cameras:
   row={}
   for key in ['_timestamp','_timestamp_last_update']:
    val=getattr(camera,key,None);row[key]=val.detach().cpu().tolist() if hasattr(val,'detach') else None
   clocks.append(row)
  return {'received_monotonic_s':time.monotonic(),'native_physics_time_s':float(value) if value is not None else None,'camera_accumulated_dt_counters_s':clocks,'camera_counter_scope':'sensor accumulated-dt counters include force updates; not exposure timestamps'}
 packet_timing=packet_clock()
 in_control_step=False
 if physics_logger is not None:
  native_get_dones=env._get_dones
  def audited_get_dones():
   term,trunc=native_get_dones()
   if in_control_step:physics_logger.record(env,ep,episode_steps,phase='post',native_success=bool(env.last_native[0][0]))
   return term,trunc
  env._get_dones=audited_get_dones
 spec=env.public_spec();cal=env.camera_parameters();write('public_spec.json',spec);write('camera_initial.json',cal);write('native_config.json',env.cfg.to_dict())
 tracker=Tracker(spec,cal);tracker.reward_variant=args.reward;bpolicy=TransportB(spec,cal);switch=Handoff(args.handoff)
 teacher=VisualGrasp(spec,cal,variant='visual_v7') if args.mode=='collect' else None
 approach=VisualGrasp(spec,cal,variant='visual_v7') if args.warmup_steps else None
 if approach is not None and (args.mode!='train' or args.handoff!='none'):raise ValueError('Curriculum prefix is training-only, no downstream')
 tracker.update(packet)
 from p2p_agent.cartesian import CartesianAdapter,features as cartesian_features
 adapter=CartesianAdapter(tracker.kin,spec['joint_limits_rad'],synergy=args.action_space=='cartesian_synergy') if args.action_space.startswith('cartesian') else None
 def current_features():return cartesian_features(tracker,packet) if adapter is not None else tracker.features(packet)
 f=current_features()
 with torch.random.fork_rng():
  torch.manual_seed(args.train_seed);model=DirectActorCritic(len(f),12 if args.action_space=='cartesian_synergy' else 28 if adapter is not None else 29)
 gen=torch.Generator().manual_seed(args.train_seed)
 if args.checkpoint:model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False)['model'])
 opt=torch.optim.Adam(model.parameters(),lr=1e-4)
 def save(n):
  torch.save({'model':model.state_dict(),'feature_dim':len(f),'optimizer':opt.state_dict(),'policy_rng_state':gen.get_state(),'decisions':decision,'updates':updates,'train_seed':args.train_seed,'protocol':'direct_command_v2','action_space':args.action_space,'actor_decisions':actor_decisions,'reward':args.reward},out/n)
  write(n+'.sha256',{'sha256':hashlib.sha256((out/n).read_bytes()).hexdigest()})
 save('before.pt');ep_return=0.;previous_action=np.zeros(29)
 from concurrent.futures import ThreadPoolExecutor
 pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='independent_policy') if args.handoff!='none' else None
 def infer_a(x,q):
  started=time.monotonic()
  with torch.no_grad():
   dist=model.distribution(x);value=float(model.value(x)[0]);raw=dist.mean[0]
   if args.mode=='train':raw=raw+dist.stddev[0]*torch.randn(model.action_dim,generator=gen)
   lp=float(dist.log_prob(raw[None]).sum());command=torch.tanh(raw).numpy()
   if adapter is not None:command=adapter.command(command,q)
  return raw,lp,value,command,started,time.monotonic()
 def infer_b(observation):
  started=time.monotonic()
  command=bpolicy.act(observation,tracker) if args.handoff!='none' else np.zeros(29,dtype=np.float32)
  return command,started,time.monotonic()
 while (decision<args.decisions if args.mode=='train' else ep<args.episodes):
  if (out/'STOP').exists():break
  warmup=episode_steps<args.warmup_steps
  feature_wall_start=time.monotonic();f=current_features();x=torch.tensor(f)[None]
  # Independent computations share one immutable sensor/control-time packet.
  if pool is not None:
   fa=pool.submit(infer_a,x,packet['qpos'][0].copy());fb=pool.submit(infer_b,packet)
   raw,logp,value,a,actor_wall_start,actor_wall_end=fa.result();b,b_wall_start,b_wall_end=fb.result()
  else:
   raw,logp,value,a,actor_wall_start,actor_wall_end=infer_a(x,packet['qpos'][0]);b,b_wall_start,b_wall_end=infer_b(packet)
  if teacher is not None:a=teacher.act(packet)[0]
  if teacher is not None:data.append((f.copy(),a.copy(),ep,episode_steps))
  with (out/'decisions.jsonl').open('a') as file:file.write(json.dumps({'decision':decision,'episode':ep,'step':episode_steps,'features':f.tolist(),'raw_action':raw.tolist(),'candidate_A':a.tolist(),'candidate_B':b.tolist(),'source_camera_frame':packet['camera_frame'].tolist(),'source_time_s':packet['time_s'].tolist(),'packet_timing':packet_timing,'wall_monotonic_s':time.monotonic(),'feature_wall_start':feature_wall_start,'A_wall_start':actor_wall_start,'A_wall_end':actor_wall_end,'B_wall_start':b_wall_start,'B_wall_end':b_wall_end,'candidate_compute_overlap_s':max(0.,min(actor_wall_end,b_wall_end)-max(actor_wall_start,b_wall_start)),'rgb':tracker.trace,'B':bpolicy.trace})+'\n')
  reward=0.;done=False
  if episode_steps==0:video=imageio.get_writer(out/f'episode_{ep:04d}.mp4',fps=30,macro_block_size=1)
  for hold in range(6):
   if teacher is not None and hold>0:
    a=teacher.act(packet)[0];data.append((current_features().copy(),a.copy(),ep,episode_steps))
   action,owner=switch.select(a,b,tracker,bpolicy) if args.handoff!='none' else (a,'program' if teacher is not None else 'A')
   if warmup:
    approach.stage='approach';approach.phase=0;action=approach.act(packet)[0]
    open_hand=np.zeros(22);open_hand[0]=.2;lims=np.asarray(spec['joint_limits_rad'])[7:]
    action[7:]=np.clip(2*(open_hand-lims[:,0])/(lims[:,1]-lims[:,0])-1,-1,1);owner='open_hand_approach_curriculum'
   if episode_steps%2==0:video.append_data(np.concatenate(list(packet['rgb'][0]),axis=1))
   if episode_steps%60==0 or (switch.events and switch.events[-1]['step']==episode_steps):np.savez_compressed(out/f'legal_ep{ep:04d}_step{episode_steps:04d}.npz',**{k:packet[k] for k in ['rgb','qpos','qvel','camera_frame','time_s']})
   issued={'event':'issued','episode':ep,'step':episode_steps,'control_index':env.control_count+1,'decision':decision,'candidate_age_steps':hold,'camera_frame':packet['camera_frame'].tolist(),'sensor_time_s':packet['time_s'].tolist(),'packet_timing':packet_timing,'wall_monotonic_s':time.monotonic(),'qpos':packet['qpos'][0].tolist(),'qvel':packet['qvel'][0].tolist(),'candidate_A':a.tolist(),'candidate_B':b.tolist(),'action':action.tolist(),'owner':owner,'rgb':tracker.trace,'B':bpolicy.trace,'action_delta_l2_mixed_units':float(np.linalg.norm(action-previous_action)),'arm_target_rate_nominal_rad_s':(.15*action[:7]).tolist(),'hand_target_rad_before_native_delay_and_smoothing':(np.asarray(spec['joint_limits_rad'])[7:,0]+.5*(action[7:]+1)*np.diff(np.asarray(spec['joint_limits_rad'])[7:],axis=1)[:,0]).tolist(),'native_delay_support_control_steps':[0,3]}
   with (out/'control_journal.jsonl').open('a') as file:file.write(json.dumps(issued)+'\n')
   traj.append((ep,episode_steps,packet['qpos'][0].copy(),packet['qvel'][0].copy(),a.copy(),b.copy(),action.copy(),owner))
   tracker.observe_action(action);bpolicy.observe_action(action);previous_action=action.copy()
   if physics_logger is not None and episode_steps==0:physics_logger.record(env,ep,episode_steps,phase='initial')
   in_control_step=True
   packet,success,term,trunc=env.step_legal(action[None]);in_control_step=False;packet_timing=packet_clock();episode_steps+=1;done=bool((term|trunc)[0]);native=bool(success[0])
   with (out/'control_journal.jsonl').open('a') as file:file.write(json.dumps({'event':'completed','control_steps':env.control_count,'resets':env.reset_count,'physics_steps':env.physics_count,'wall_s':time.monotonic()-start})+'\n')
   if not done:tracker.update(packet);r=tracker.reward(native)
   else:r=10.*native
   reward+=r;ep_return+=r
   if done:break
  if not warmup:
   buffer.append((f,raw.numpy(),logp,value,reward-.0005*float(np.mean(a*a)),float(done)))
   actor_decisions+=1
  decision+=1
  if done:
   video.close();video=None
   for attempt in switch.attempts:
    if attempt['outcome']=='pending':attempt['outcome']='window_unobserved' if episode_steps-attempt['step']<30 else 'no_confirmed_progress'
    attempt.setdefault('end_step',episode_steps)
   row={'episode':ep,'env_seed':args.env_seed+ep,'steps':episode_steps,'native_success':native,'terminated':bool(term[0]),'truncated':bool(trunc[0]),'proxy_return':ep_return,'max_lift_proxy_m':tracker.max_lift,'stable_proxy_reached':tracker.ever_stable,'takeovers':sum(e['event']=='takeover' for e in switch.events),'post_takeover_stable_progress_proxy':switch.post_success,'events':switch.events,'handoff_attempts':switch.attempts}
   records.append(row);write('episodes.json',records);print('EPISODE',json.dumps(row),flush=True)
   ep+=1;episode_steps=0;ep_return=0.
   if args.mode!='train' and ep>=args.episodes:break
   packet=env.reset_legal(args.env_seed+ep);packet_timing=packet_clock();tracker.reset();tracker.update(packet);bpolicy.reset();switch.reset();previous_action=np.zeros(29)
   if teacher is not None:teacher.reset()
   if approach is not None:approach.reset()
  if args.mode=='train' and len(buffer)>=512:
   with torch.no_grad():last_value=float(model.value(torch.tensor(current_features())[None])[0])
   stat=ppo_update(model,opt,buffer,last_value,gen);updates+=stat['optimizer_updates'];buffer=[]
   stat.update(decisions=decision,control_steps=env.control_count,wall_s=time.monotonic()-start)
   with (out/'updates.jsonl').open('a') as file:file.write(json.dumps(stat)+'\n')
   save(f'checkpoint_{decision:06d}.pt');print('UPDATE',json.dumps(stat),flush=True)
  elif args.mode!='train':buffer=[]
  if decision%64==0:write('heartbeat.json',{'pid':os.getpid(),'decisions':decision,'control_steps':env.control_count,'resets':env.reset_count,'updates':updates,'episodes':ep,'wall_s':time.monotonic()-start})
 if args.mode=='train' and buffer:
  with torch.no_grad():last_value=float(model.value(torch.tensor(current_features())[None])[0])
  stat=ppo_update(model,opt,buffer,last_value,gen);updates+=stat['optimizer_updates']
 save('after.pt')
 write('results.json',{'episodes':records,'control_steps':env.control_count,'resets':env.reset_count,'physics_steps_observed':env.physics_count,'decisions':decision,'optimizer_updates':updates,'actor_decisions':actor_decisions,'wall_s':time.monotonic()-start,'partial_episode_steps':episode_steps,'completed_requested_batch':not(out/'STOP').exists()})
except BaseException:
 error=True;(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
 write('failure_cost.json',{'control_steps':0 if env is None else env.control_count,'resets':0 if env is None else env.reset_count,'updates':updates,'wall_s':time.monotonic()-start})
finally:
 if pool is not None:pool.shutdown(wait=True)
 if video is not None:video.close()
 if data:
  np.savez_compressed(out/'own_program_data.npz',features=np.stack([r[0] for r in data]),actions=np.stack([r[1] for r in data]),episode=[r[2] for r in data],step=[r[3] for r in data])
 if traj:
  keys=['episode','step','qpos','qvel','candidate_A','candidate_B','action','owner'];np.savez_compressed(out/'trajectory.npz',**{k:np.asarray([r[i] for r in traj]) for i,k in enumerate(keys)})
 write('process_receipt.json',{'wall_s_through_storage':time.monotonic()-start,'control_steps':0 if env is None else env.control_count,'resets':0 if env is None else env.reset_count,'optimizer_updates':updates})
 sys.stdout.flush();sys.stderr.flush();os._exit(1 if error else 0)
