from pathlib import Path
import os,sys,json,time,traceback,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor/play2perfect')]
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=120);p.add_argument('--num-envs',type=int,default=3);args=p.parse_args()
out=Path(args.out);out.mkdir(parents=True,exist_ok=False);(out/'pid').write_text(str(os.getpid()));started=time.monotonic();env=None;error=False
try:
 import faulthandler;faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=True)
 from isaaclab.app import AppLauncher
 app=AppLauncher(headless=True,enable_cameras=True,device='cpu',kit_args='--/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=4 --/persistent/physics/numThreads=2 --/app/extensions/fsWatcherEnabled=false').app
 import numpy as np,torch,imageio.v2 as imageio
 torch.set_num_threads(2)
 from p2p_agent.play_runtime import make_play
 env=make_play(num_envs=args.num_envs);packet=env.reset_legal(1300000);faulthandler.cancel_dump_traceback_later();spec=env.public_spec();lims=np.asarray(spec['joint_limits_rad'])
 (out/'spec.json').write_text(json.dumps(spec,indent=2,default=str));(out/'config.json').write_text(json.dumps(env.cfg.to_dict(),indent=2,default=str))
 (out/'calibration.json').write_text(json.dumps([env.camera_parameters(i) for i in range(env.num_envs)],indent=2))
 for step in range(args.steps+1):
  if step%30==0:
   np.savez_compressed(out/f'packet_{step:04d}.npz',**{k:v for k,v in packet.items() if k!='tactile'},**{'tactile_'+k:v for k,v in packet['tactile'].items()})
   imageio.imwrite(out/f'frame_{step:04d}.jpg',np.concatenate([np.concatenate(list(im),axis=1) for im in packet['rgb']],axis=0))
   print('STEP',step,'force max',np.linalg.norm(packet['tactile']['force_w_N'],axis=-1).max(),'valid',packet['tactile']['valid'].sum(),flush=True)
  if step==args.steps:break
  action=np.zeros((env.num_envs,29),np.float32);action[:,7:]=np.clip(2*(packet['qpos'][:,7:]-lims[7:,0])/np.diff(lims[7:],axis=1)[:,0]-1,-1,1)
  packet=env.step_legal(action)
except BaseException:
 error=True;(out/'error.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 (out/'receipt.json').write_text(json.dumps({'wall_s':time.monotonic()-started,'controls':0 if env is None else env.control_count,'physics_samples':0 if env is None else env.physics_count,'resets':0 if env is None else env.reset_count,'error':error},indent=2))
 sys.stdout.flush();sys.stderr.flush();os._exit(int(error))
