from pathlib import Path
import os,sys,argparse,json,time,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor/play2perfect')]
parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);parser.add_argument('--seed',type=int,default=1100000)
parser.add_argument('--episodes',type=int,default=1);parser.add_argument('--steps',type=int,default=180);parser.add_argument('--mode',default='probe');parser.add_argument('--num-envs',type=int,default=1)
args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
start=time.monotonic();(out/'request.json').write_text(json.dumps(vars(args),indent=2));(out/'pid').write_text(str(os.getpid()))
import shutil
for folder in ['src','scripts']:
 shutil.copytree(ROOT/folder,out/'source'/folder,ignore=shutil.ignore_patterns('__pycache__'))
import faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(120,repeat=True)
from isaaclab.app import AppLauncher
app=AppLauncher(headless=True,enable_cameras=True,device='cpu',kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=4 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
import numpy as np
import torch
import imageio.v2 as imageio
torch.set_num_threads(2)
from p2p_agent.runtime import make_env

def write_json(name,value):
 (out/name).write_text(json.dumps(value,indent=2,default=str))

env=None;rows=[];rgbs=[];actions=[];qs=[];vs=[];scores=[];frames=[];elapsed=[]
try:
 env=make_env(args.seed,args.num_envs);faulthandler.cancel_dump_traceback_later();packet=env.reset_legal(args.seed)
 spec=env.public_spec();write_json('public_spec.json',spec);write_json('native_config.json',env.cfg.to_dict())
 write_json('camera_initial.json',env.camera_parameters())
 limits=np.array(spec['joint_limits_rad']);initial=packet['qpos'].copy()
 from p2p_agent.baseline import VisualGrasp
 policy=VisualGrasp(spec,env.camera_parameters(),variant=args.mode) if args.mode.startswith('visual') else None
 for k in range(args.steps):
  a=np.zeros_like(initial);a[:,7:]=np.clip(2*(initial[:,7:]-limits[None,7:,0])/(limits[None,7:,1]-limits[None,7:,0])-1,-1,1)
  if args.mode=='probe' and k%120<60:a[:,0]=.15
  if args.mode=='probe' and k%120>=60:a[:,0]=-.15
  if policy is not None:a=policy.act(packet)
  if policy is not None and k%30==0:
   print('VISUAL',policy.trace,flush=True)
   from p2p_agent.vision import three_view_calibration
   from p2p_agent.camera_rigs import renderer_pose_ros
   predicted=three_view_calibration(env.camera_parameters(),spec,policy.kin.fk(packet['qpos'][0]))
   actual=env.camera_parameters()
   predicted_pose=renderer_pose_ros(predicted[2][0]['cameraViewTransform'])
   actual_pose=renderer_pose_ros(actual[2][0]['cameraViewTransform'])
   with (out/'camera_sync.jsonl').open('a') as f:
    f.write(json.dumps({'step':k,'wrist_position_error_m':float(np.linalg.norm(predicted_pose[:3]-actual_pose[:3])),
      'predicted_wrist_pose':predicted_pose.tolist(),'rendered_wrist_pose':actual_pose.tolist()})+'\n')
  if policy is not None:
   with (out/'policy_trace.jsonl').open('a') as f:f.write(json.dumps(dict(step=k,**policy.trace))+'\n')
  qs.append(packet['qpos']);vs.append(packet['qvel']);actions.append(a);frames.append(packet['camera_frame']);rgbs.append(packet['rgb'])
  t=time.monotonic();packet,success,term,trunc=env.step_legal(a);elapsed.append(time.monotonic()-t);scores.append(success)
  if k%30==0:print('PROGRESS',k,'qdelta',float(np.linalg.norm(packet['qpos'][0,:7]-initial[0,:7])),'success',success.tolist(),flush=True)
  if np.any(term|trunc):
   rows.append({'step':k+1,'success':success.tolist(),'terminated':term.tolist(),'truncated':trunc.tolist()});write_json('episodes.partial.json',rows)
   if len(rows)>=args.episodes:break
   packet=env.reset_legal(args.seed+len(rows));initial=packet['qpos'].copy()
   if policy is not None:policy.reset()
 write_json('camera_final.json',env.camera_parameters())
 write_json('results.json',{'episodes':rows,'control_steps':env.control_count,'resets':env.reset_count,'physics_steps_observed':env.physics_count,'wall_s':time.monotonic()-start,'step_p50_s':float(np.median(elapsed)),'step_p95_s':float(np.quantile(elapsed,.95)), 'status':'interface_probe_complete_not_task_evaluation'})
except BaseException:
 (out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
 write_json('failure_cost.json',{'control_steps':0 if env is None else env.control_count,'resets':0 if env is None else env.reset_count,'wall_s':time.monotonic()-start})
finally:
 if qs:np.savez_compressed(out/'trajectory.npz',qpos=qs,qvel=vs,action=actions,success=scores,camera_frame=frames,step_wall_s=elapsed)
 if rgbs:
  rgb=np.stack(rgbs);np.savez_compressed(out/'rgb.npz',rgb=rgb)
  for t in [0,min(30,len(rgb)-1),len(rgb)-1]:imageio.imwrite(out/f'frame_{t:04d}.png',np.concatenate(list(rgb[t,0]),axis=1))
  with imageio.get_writer(out/'three_views.mp4',fps=60,macro_block_size=1) as writer:
   for frame in rgb[:,0]:writer.append_data(np.concatenate(list(frame),axis=1))
 sys.stdout.flush();sys.stderr.flush();os._exit(1 if (out/'error.txt').exists() else 0)
