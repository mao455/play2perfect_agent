from pathlib import Path
import os,sys,json,argparse,time,traceback,shutil,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor/play2perfect')]
pa=argparse.ArgumentParser();pa.add_argument('--out',required=True);pa.add_argument('--decisions',type=int,default=4096)
pa.add_argument('--train-seed',type=int,default=71);pa.add_argument('--env-seed',type=int,default=1110000)
pa.add_argument('--source-root');pa.add_argument('--checkpoint');pa.add_argument('--eval-episodes',type=int,default=0);pa.add_argument('--zero',action='store_true')
args=pa.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
def write(n,v):(out/n).write_text(json.dumps(v,indent=2,default=str))
write('request.json',vars(args));(out/'pid').write_text(str(os.getpid()))
for folder in ['src','scripts']:shutil.copytree(ROOT/folder,out/'source'/folder,ignore=shutil.ignore_patterns('__pycache__'))
if args.source_root:sys.path.insert(0,str(Path(args.source_root).resolve()/'src'))
(out/'source'/'vendor').symlink_to(ROOT/'vendor',target_is_directory=True)
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(120,repeat=True)
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,enable_cameras=True,device='cpu',kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=4 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
import numpy as np,torch,imageio.v2 as imageio
torch.set_num_threads(2)
from p2p_agent.runtime import make_env
from p2p_agent.baseline import VisualGrasp
from p2p_agent.learning import ActorCritic,features,apply_residual,LegalReward,ppo_update

env=None;records=[];updates=0;ep=0;episode_steps=0;episode_return=0;decision=0;buffer=[];video=None;last_base=None
trajectories={'qpos':[],'qvel':[],'base_action':[],'action':[],'raw_residual':[],'episode':[],'step':[],'success':[]}
try:
 env=make_env(args.env_seed);faulthandler.cancel_dump_traceback_later();packet=env.reset_legal(args.env_seed);spec=env.public_spec();calib=env.camera_parameters()
 write('public_spec.json',spec);write('native_config.json',env.cfg.to_dict());write('camera_initial.json',calib)
 program=VisualGrasp(spec,calib,variant='visual_v2');rewarder=LegalReward(calib,program.kin)
 base=program.act(packet);f=features(packet,base,spec,program)
 with torch.random.fork_rng():
  torch.manual_seed(args.train_seed);model=ActorCritic(len(f))
 gen=torch.Generator().manual_seed(args.train_seed)
 if args.checkpoint:model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False)['model'])
 opt=torch.optim.Adam(model.parameters(),lr=3e-4)
 def save(name):
  path=out/name;torch.save({'model':model.state_dict(),'feature_dim':len(f),'decision':decision,'updates':updates,
   'optimizer':opt.state_dict(),'train_seed':args.train_seed,'reward':'legal_rgb_fk_proximity_lower_hull_v3'},path)
  write(name+'.sha256',{'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
 save('before.pt')
 while decision<args.decisions:
  if (out/'STOP').exists():save('interrupted.pt');break
  x=torch.tensor(f)[None]
  with torch.no_grad():
   dist=model.distribution(x);value=float(model.value(x)[0])
   if args.zero:raw=torch.zeros(12)
   elif args.eval_episodes:raw=dist.mean[0]
   else:raw=dist.mean[0]+dist.stddev[0]*torch.randn(12,generator=gen)
   lp=float(dist.log_prob(raw[None]).sum())
  raw_np=raw.numpy();total_reward=0.;done=False;native_success=False
  if episode_steps==0:
   video=imageio.get_writer(out/f'episode_{ep:04d}.mp4',fps=30,macro_block_size=1)
   write(f'episode_{ep:04d}.start.json',{'env_seed':args.env_seed+ep,'qpos':packet['qpos'].tolist()})
  for hold in range(6):
   if hold>0:base=program.act(packet)
   action=apply_residual(base,raw_np,spec)
   trajectories['qpos'].append(packet['qpos'][0]);trajectories['qvel'].append(packet['qvel'][0])
   trajectories['base_action'].append(base[0]);trajectories['action'].append(action[0]);trajectories['raw_residual'].append(raw_np)
   trajectories['episode'].append(ep);trajectories['step'].append(episode_steps)
   if episode_steps%2==0:video.append_data(np.concatenate(list(packet['rgb'][0]),axis=1))
   with (out/'control_journal.jsonl').open('a') as file:
    file.write(json.dumps({'event':'issued','control_steps':env.control_count+1,'resets':env.reset_count,
      'episode':ep,'episode_step':episode_steps,'qpos':packet['qpos'][0].tolist(),
      'qvel':packet['qvel'][0].tolist(),'action':action[0].tolist(),'base_action':base[0].tolist()})+'\n')
   packet,success,term,trunc=env.step_legal(action);
   with (out/'control_journal.jsonl').open('a') as file:
    file.write(json.dumps({'event':'completed','control_steps':env.control_count,'resets':env.reset_count,
      'physics_steps':env.physics_count,'updates':updates,'wall_s':time.monotonic()-start})+'\n')
   native_success=bool(success[0]);done=bool((term|trunc)[0])
   trajectories['success'].append(native_success);episode_steps+=1
   if not done:r,diagnosis=rewarder.observe(packet,native_success)
   else:r=10.*native_success;diagnosis={'terminal':True}
   r-=.002*float(np.mean(np.tanh(raw_np)**2));total_reward+=r;episode_return+=r
   if episode_steps%30==0:
    with (out/'diagnostics.jsonl').open('a') as file:file.write(json.dumps({'episode':ep,'step':episode_steps,'program':program.trace,'rgb':diagnosis})+'\n')
   if done:break
  buffer.append((f,raw_np,lp,value,total_reward,float(done)))
  decision+=1
  if done:
   video.close();video=None
   row={'episode':ep,'env_seed':args.env_seed+ep,'steps':episode_steps,'native_success':native_success,
    'terminated':bool(term[0]),'truncated':bool(trunc[0]),'proxy_return':episode_return,
    'rgb_max_lift_proxy_m':rewarder.max_lift,'rgb_visible_fraction':rewarder.valid/max(1,rewarder.total)}
   records.append(row);write('episodes.json',records);print('EPISODE',json.dumps(row),flush=True)
   ep+=1;episode_steps=0;episode_return=0
   if args.eval_episodes and ep>=args.eval_episodes:break
   packet=env.reset_legal(args.env_seed+ep);program.reset();rewarder.reset()
  base=program.act(packet);f=features(packet,base,spec,program)
  if not args.eval_episodes and len(buffer)>=512:
   with torch.no_grad():last_value=float(model.value(torch.tensor(f)[None])[0])
   stat=ppo_update(model,opt,buffer,last_value,gen);updates+=stat['optimizer_updates'];buffer=[]
   stat.update(decisions=decision,control_steps=env.control_count,wall_s=time.monotonic()-start)
   with (out/'updates.jsonl').open('a') as file:file.write(json.dumps(stat)+'\n')
   save(f'checkpoint_{decision:06d}.pt');print('UPDATE',json.dumps(stat),flush=True)
  if decision%128==0:
   write('heartbeat.json',{'pid':os.getpid(),'decisions':decision,'control_steps':env.control_count,'resets':env.reset_count,
     'updates':updates,'episodes':ep,'wall_s':time.monotonic()-start})
 if not args.eval_episodes and buffer:
  with torch.no_grad():last_value=float(model.value(torch.tensor(f)[None])[0])
  stat=ppo_update(model,opt,buffer,last_value,gen);updates+=stat['optimizer_updates']
 save('after.pt')
 write('results.json',{'episodes':records,'control_steps':env.control_count,'resets':env.reset_count,
  'physics_steps_observed':env.physics_count,'decisions':decision,'optimizer_updates':updates,
  'wall_s':time.monotonic()-start,'partial_episode_steps':episode_steps,'completed_requested_batch':decision>=args.decisions or (args.eval_episodes>0 and ep>=args.eval_episodes),'cooperatively_stopped':(out/'STOP').exists()})
except BaseException:
 (out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
 write('failure_cost.json',{'control_steps':0 if env is None else env.control_count,'resets':0 if env is None else env.reset_count,
   'updates':updates,'wall_s':time.monotonic()-start})
finally:
 if video is not None:video.close()
 if trajectories['action']:np.savez_compressed(out/'trajectory.npz',**{k:np.asarray(v) for k,v in trajectories.items()})
 sys.stdout.flush();sys.stderr.flush();os._exit(1 if (out/'error.txt').exists() else 0)
