"""Trusted frozen-evaluation-only recorder; no values returned to the policies.
Never construct or call PhysicalRecorder during development/training; the verifier is safe in all modes.
"""
from pathlib import Path
import json,hashlib

def verify(args,root):
    if args.physical_audit and not args.freeze:raise ValueError('Physical audit requires a preregistered frozen evaluation')
    if getattr(args,'mode',None)=='train' and args.handoff!='none':raise ValueError('Joint A/B training is not implemented; train independent A and evaluate handoff separately')
    if not args.freeze:return
    if args.mode!='eval' or args.warmup_steps:raise ValueError('Frozen native evaluation cannot train or use a curriculum prefix')
    d=json.loads(Path(args.freeze).read_text());c=d['conditions'][args.condition]
    expected={'action_space':c['action_space'],'handoff':c['handoff'],'env_seed':d['env_seed'],'episodes':d['episodes'],'reward':d.get('evaluation_reward','comotion'),'physical_audit':c.get('physical_audit',False)}
    for k,v in expected.items():
        if getattr(args,k)!=v:raise ValueError('Frozen argument mismatch: '+k)
    if Path(args.checkpoint).resolve()!=(root/c['checkpoint']).resolve():raise ValueError('Checkpoint path mismatch')
    for p,sha in d['file_sha256'].items():
        if hashlib.sha256((root/p).read_bytes()).hexdigest()!=sha:raise ValueError('Frozen file mismatch: '+p)

class PhysicalRecorder:
    def __init__(self,path):self.path=Path(path)
    def record(self,env,episode,step,phase='post',native_success=False):
        # Privileged truth stays in this isolated audit file, not packets, features,
        # rewards, selection, or controller memory. Sampling has no environment step.
        row={'episode':episode,'step':step,'control_count':env.control_count,'phase':phase,'native_success':bool(native_success),
             'qpos_canonical':env.robot.data.joint_pos[0,env._perm_lab_to_canon].detach().cpu().tolist(),
             'qvel_canonical':env.robot.data.joint_vel[0,env._perm_lab_to_canon].detach().cpu().tolist(),
             'object_position_w':env.object.data.root_pos_w[0].detach().cpu().tolist(),
             'object_quaternion_wxyz':env.object.data.root_quat_w[0].detach().cpu().tolist(),
             'object_velocity_w':env.object.data.root_vel_w[0].detach().cpu().tolist(),
             'hole_position_w':env.hole.data.root_pos_w[0].detach().cpu().tolist(),
             'hole_quaternion_wxyz':env.hole.data.root_quat_w[0].detach().cpu().tolist(),
             'table_top_world_z':float(env._table_z_per_env[0].detach().cpu())+.15+float(env.scene.env_origins[0,2].detach().cpu())}
        with self.path.open('a') as file:file.write(json.dumps(row)+'\n')
