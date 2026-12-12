"""Native runs for separate own-program data, direct PPO, and frozen handoff eval."""
from pathlib import Path
import argparse,os,sys,json,time,hashlib,shutil,traceback
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--mode',choices=['collect','train','eval'],required=True)
p.add_argument('--episodes',type=int,default=16);p.add_argument('--decisions',type=int,default=8192);p.add_argument('--env-seed',type=int,default=1200000);p.add_argument('--train-seed',type=int,default=101);p.add_argument('--checkpoint');p.add_argument('--handoff',choices=['none','fixed','continuous'],default='none')
args=p.parse_args();out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
def write(n,v):(out/n).write_text(json.dumps(v,indent=2,ensure_ascii=False,default=str))
write('request.json',vars(args));(out/'pid').write_text(str(os.getpid()))
for folder in ['src','scripts']:shutil.copytree(ROOT/folder,out/'source'/folder,ignore=shutil.ignore_patterns('__pycache__'))
(out/'source/vendor').symlink_to(ROOT/'vendor',target_is_directory=True)
write('source_provenance.json',{'files':{str(x.relative_to(out/'source')):hashlib.sha256(x.read_bytes()).hexdigest() for x in (out/'source').rglob('*') if x.is_file() and 'vendor' not in x.relative_to(out/'source').parts}})
sys.path[:0]=[str(out/'source/src'),str(ROOT/'vendor/play2perfect')]
env=None;video=None;updates=0;decision=0;ep=0;episode_steps=0;records=[];buffer=[];data=[];traj=[];error=False;model=None
try:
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
 spec=env.public_spec();cal=env.camera_parameters();write('public_spec.json',spec);write('camera_initial.json',cal);write('native_config.json',env.cfg.to_dict())
 tracker=Tracker(spec,cal);bpolicy=TransportB(spec,cal);switch=Handoff(args.handoff)
 teacher=VisualGrasp(spec,cal,variant='visual_v7') if args.mode=='collect' else None
 tracker.update(packet);f=tracker.features(packet)
 with torch.random.fork_rng():
  torch.manual_seed(args.train_seed);model=DirectActorCritic(len(f))
 gen=torch.Generator().manual_seed(args.train_seed)
 if args.checkpoint:model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False)['model'])
 opt=torch.optim.Adam(model.parameters(),lr=1e-4)
 def save(n):
  torch.save({'model':model.state_dict(),'feature_dim':len(f),'optimizer':opt.state_dict(),'policy_rng_state':gen.get_state(),'decisions':decision,'updates':updates,'train_seed':args.train_seed,'protocol':'direct_native_command_v1'},out/n)
  write(n+'.sha256',{'sha256':hashlib.sha256((out/n).read_bytes()).hexdigest()})
 save('before.pt');ep_return=0.;previous_action=np.zeros(29)
 while (decision<args.decisions if args.mode=='train' else ep<args.episodes):
  if (out/'STOP').exists():break
  f=tracker.features(packet);x=torch.tensor(f)[None]
  with torch.no_grad():
   dist=model.distribution(x);value=float(model.value(x)[0]);raw=dist.mean[0]
   if args.mode=='train':raw=raw+dist.stddev[0]*torch.randn(29,generator=gen)
   logp=float(dist.log_prob(raw[None]).sum());a=torch.tanh(raw).numpy()
  if teacher is not None:a=teacher.act(packet)[0]
  b=bpolicy.act(packet,tracker) if args.handoff!='none' else np.zeros(29,dtype=np.float32)
  if teacher is not None:data.append((f.copy(),a.copy(),ep,episode_steps))
  with (out/'decisions.jsonl').open('a') as file:file.write(json.dumps({'decision':decision,'episode':ep,'step':episode_steps,'features':f.tolist(),'raw_action':raw.tolist(),'candidate_A':a.tolist(),'candidate_B':b.tolist(),'source_camera_frame':packet['camera_frame'].tolist(),'source_time_s':packet['time_s'].tolist(),'wall_monotonic_s':time.monotonic(),'rgb':tracker.trace,'B':bpolicy.trace})+'\n')
  reward=0.;done=False
  if episode_steps==0:video=imageio.get_writer(out/f'episode_{ep:04d}.mp4',fps=30,macro_block_size=1)
  for hold in range(6):
   if teacher is not None and hold>0:
    a=teacher.act(packet)[0];data.append((tracker.features(packet).copy(),a.copy(),ep,episode_steps))
   action,owner=switch.select(a,b,tracker,bpolicy) if args.handoff!='none' else (a,'program' if teacher is not None else 'A')
   if episode_steps%2==0:video.append_data(np.concatenate(list(packet['rgb'][0]),axis=1))
   if episode_steps%60==0 or (switch.events and switch.events[-1]['step']==episode_steps):np.savez_compressed(out/f'legal_ep{ep:04d}_step{episode_steps:04d}.npz',**{k:packet[k] for k in ['rgb','qpos','qvel','camera_frame','time_s']})
   issued={'event':'issued','episode':ep,'step':episode_steps,'control_index':env.control_count+1,'decision':decision,'candidate_age_steps':hold,'camera_frame':packet['camera_frame'].tolist(),'sensor_time_s':packet['time_s'].tolist(),'wall_monotonic_s':time.monotonic(),'qpos':packet['qpos'][0].tolist(),'qvel':packet['qvel'][0].tolist(),'candidate_A':a.tolist(),'candidate_B':b.tolist(),'action':action.tolist(),'owner':owner,'rgb':tracker.trace,'B':bpolicy.trace,'action_delta_l2':float(np.linalg.norm(action-previous_action))}
   with (out/'control_journal.jsonl').open('a') as file:file.write(json.dumps(issued)+'\n')
   traj.append((ep,episode_steps,packet['qpos'][0].copy(),packet['qvel'][0].copy(),a.copy(),b.copy(),action.copy(),owner))
   tracker.observe_action(action);bpolicy.observe_action(action);previous_action=action.copy()
   packet,success,term,trunc=env.step_legal(action[None]);episode_steps+=1;done=bool((term|trunc)[0]);native=bool(success[0])
   with (out/'control_journal.jsonl').open('a') as file:file.write(json.dumps({'event':'completed','control_steps':env.control_count,'resets':env.reset_count,'physics_steps':env.physics_count,'wall_s':time.monotonic()-start})+'\n')
   if not done:tracker.update(packet);r=tracker.reward(native)
   else:r=10.*native
   reward+=r;ep_return+=r
   if done:break
  buffer.append((f,raw.numpy(),logp,value,reward-.0005*float(np.mean(a*a)),float(done)));decision+=1
  if done:
   video.close();video=None
   row={'episode':ep,'env_seed':args.env_seed+ep,'steps':episode_steps,'native_success':native,'terminated':bool(term[0]),'truncated':bool(trunc[0]),'proxy_return':ep_return,'max_lift_proxy_m':tracker.max_lift,'stable_proxy_reached':tracker.ever_stable,'takeovers':sum(e['event']=='takeover' for e in switch.events),'post_takeover_stable_progress_proxy':switch.post_success,'events':switch.events}
   records.append(row);write('episodes.json',records);print('EPISODE',json.dumps(row),flush=True)
   ep+=1;episode_steps=0;ep_return=0.
   if args.mode!='train' and ep>=args.episodes:break
   packet=env.reset_legal(args.env_seed+ep);tracker.reset();tracker.update(packet);bpolicy.reset();switch.reset();previous_action=np.zeros(29)
   if teacher is not None:teacher.reset()
  if args.mode=='train' and len(buffer)>=512:
   with torch.no_grad():last_value=float(model.value(torch.tensor(tracker.features(packet))[None])[0])
   stat=ppo_update(model,opt,buffer,last_value,gen);updates+=stat['optimizer_updates'];buffer=[]
   stat.update(decisions=decision,control_steps=env.control_count,wall_s=time.monotonic()-start)
   with (out/'updates.jsonl').open('a') as file:file.write(json.dumps(stat)+'\n')
   save(f'checkpoint_{decision:06d}.pt');print('UPDATE',json.dumps(stat),flush=True)
  elif args.mode!='train':buffer=[]
  if decision%64==0:write('heartbeat.json',{'pid':os.getpid(),'decisions':decision,'control_steps':env.control_count,'resets':env.reset_count,'updates':updates,'episodes':ep,'wall_s':time.monotonic()-start})
 if args.mode=='train' and buffer:
  with torch.no_grad():last_value=float(model.value(torch.tensor(tracker.features(packet))[None])[0])
  stat=ppo_update(model,opt,buffer,last_value,gen);updates+=stat['optimizer_updates']
 save('after.pt')
 write('results.json',{'episodes':records,'control_steps':env.control_count,'resets':env.reset_count,'physics_steps_observed':env.physics_count,'decisions':decision,'optimizer_updates':updates,'wall_s':time.monotonic()-start,'partial_episode_steps':episode_steps,'completed_requested_batch':not(out/'STOP').exists()})
except BaseException:
 error=True;(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
 write('failure_cost.json',{'control_steps':0 if env is None else env.control_count,'resets':0 if env is None else env.reset_count,'updates':updates,'wall_s':time.monotonic()-start})
finally:
 if video is not None:video.close()
 if data:
  np.savez_compressed(out/'own_program_data.npz',features=np.stack([r[0] for r in data]),actions=np.stack([r[1] for r in data]),episode=[r[2] for r in data],step=[r[3] for r in data])
 if traj:
  keys=['episode','step','qpos','qvel','candidate_A','candidate_B','action','owner'];np.savez_compressed(out/'trajectory.npz',**{k:np.asarray([r[i] for r in traj]) for i,k in enumerate(keys)})
 write('process_receipt.json',{'wall_s_through_storage':time.monotonic()-start,'control_steps':0 if env is None else env.control_count,'resets':0 if env is None else env.reset_count,'optimizer_updates':updates})
 sys.stdout.flush();sys.stderr.flush();os._exit(1 if error else 0)
