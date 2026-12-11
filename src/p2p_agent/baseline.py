"""New visual grasp program developed from public geometry and local RGB."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .kinematics import Kinematics
from .vision import estimate_bar

class VisualGrasp:
    def __init__(self,spec,calibration,close=.55,variant='visual'):
        self.variant=variant
        self.spec=spec;self.calibration=calibration;self.kin=Kinematics(spec)
        self.limits=np.array(spec['joint_limits_rad']);self.close=close
        self.reset()
    def reset(self):
        self.t=0;self.estimate=None;self.stage='approach';self.phase=0;self.target=None
        self.trace={};self.initial=None;self.qtarget=None;self.initial_rotation=None;self.best_visibility=0.
    def act(self,packet):
        q=packet['qpos'][0];wrist,j=self.kin.wrist_jacobian(q)
        if self.initial is None:self.initial=q.copy();self.initial_rotation=wrist[:3,:3].copy()
        if self.t%12==0 and self.stage=='approach':
            e=estimate_bar(packet['rgb'][0],self.calibration)
            if e is not None and .1<e['span']<.38 and e['voxels']>25:
                if self.variant not in ('visual_v4','visual_v5','visual_v6'):
                    self.estimate=e
                elif self.estimate is None or (e['span']>.20 and e['voxels']>=.70*self.best_visibility
                        and (self.t<60 or np.linalg.norm(e['center']-self.estimate['center'])<.03)):
                    self.estimate=e;self.best_visibility=max(self.best_visibility,e['voxels'])
        a=np.zeros(29);hand=np.zeros(22);hand[0]=.2 if self.variant in ('visual_v2','visual_v3','visual_v4','visual_v5','visual_v6','visual_v7') else 1.2
        if self.variant in ('visual_v5','visual_v6'):
            hand[0]=1.2;hand[2]=.45;hand[4]=.45
        if self.estimate is not None:
            e=self.estimate;axis=e['axis'].copy()
            if np.dot(axis,wrist[:3,0])<0:axis=-axis
            up=np.array([0.,0.,1.]);r=np.stack([axis,up,np.cross(axis,up)],axis=1)
            if self.variant in ('visual_v2','visual_v7'):r=self.initial_rotation.copy()
            if self.variant in ('visual_v4','visual_v5','visual_v6'):
                delta=Rotation.from_matrix(r@self.initial_rotation.T).as_rotvec()
                r=Rotation.from_rotvec(.5*delta).as_matrix()@self.initial_rotation
            if self.target is None or self.stage=='approach':
                self.target=e['center']-r@np.array([0.,-.08 if self.variant in ('visual_v2','visual_v3','visual_v4','visual_v5','visual_v6','visual_v7') else -.065,.235]);self.rot=r
            pos=self.target.copy()
            if self.variant=='visual_v6' and self.stage in ('approach','close'):
                fk=self.kin.fk(q)
                grip=(fk['left_thumb_fingertip'][:3,3]+fk['left_index_fingertip'][:3,3]+fk['left_middle_fingertip'][:3,3])/3
                correction=np.clip(e['center']-grip,-.06,.06)
                pos=wrist[:3,3]+correction
                self.target=pos.copy()
            if self.stage=='lift':pos[2]+=.14
            error=np.r_[(pos-wrist[:3,3])*2.5,
                Rotation.from_matrix(self.rot@wrist[:3,:3].T).as_rotvec()*1.2]
            dq=j.T@np.linalg.solve(j@j.T+.004*np.eye(6),error)
            # Native command gives 0.15 rad/s at unit magnitude after smoothing.
            a[:7]=np.clip(dq/.15,-1,1)
            if self.variant in ('visual_v2','visual_v3','visual_v4','visual_v5','visual_v6','visual_v7') and (self.qtarget is None or self.t%30==0):
                def residual(qa):
                    qq=q.astype(np.float64);qq[:7]=qa;tt=self.kin.fk(qq)['iiwa14_link_7']
                    return np.r_[(tt[:3,3]-pos)*6,
                        Rotation.from_matrix(self.rot@tt[:3,:3].T).as_rotvec(),
                        .015*(qa-self.initial[:7])]
                self.qtarget=least_squares(residual,np.clip(q[:7].astype(np.float64),self.limits[:7,0]+.010001,self.limits[:7,1]-.010001),bounds=(self.limits[:7,0]+.01,self.limits[:7,1]-.01),max_nfev=35).x
            if self.variant in ('visual_v2','visual_v3','visual_v4','visual_v5','visual_v6','visual_v7'):a[:7]=np.clip((self.qtarget-q[:7])*(32 if self.variant=='visual_v7' else 8),-1,1)
            distance=np.linalg.norm(pos-wrist[:3,3])
            rotation=np.linalg.norm(error[3:])/1.2
            if self.stage=='approach' and distance<(.028 if self.variant in ('visual_v3','visual_v4') else .018) and rotation<.15:
                self.stage='close';self.phase=0
            if self.stage in ('close','lift'):
                amount=self.close*min(self.phase/36,1)
                if self.variant in ('visual_v2','visual_v3','visual_v4','visual_v5','visual_v6','visual_v7'):hand[0]=.2+min(self.phase/36,1)
                for i,n in enumerate(self.spec['joint_names'][7:]):
                    if any(v in n for v in ['MCP_FE','PIP','DIP']):hand[i]=amount
                    if n=='left_thumb_IP':hand[i]=amount
                self.phase+=1
                if self.variant in ('visual_v5','visual_v6'):
                    hand[0]=1.2;hand[2]=.45;hand[4]=.45
                    settled=np.max(np.abs(q[7:]-hand))<.12
                    if self.variant=='visual_v6':
                        quiet=np.max(np.abs(packet['qvel'][0,7:]))<.25
                        if self.phase>=90 and quiet and distance<.025:self.stage='lift'
                    elif self.phase>=60 and settled and distance<.022:self.stage='lift'
                elif self.phase>=60:self.stage='lift'
            self.trace={'stage':self.stage,'distance':float(distance),'rotation':float(rotation),
                'rgb_center':e['center'].tolist(),'voxel_count':e['voxels']}
        else:
            self.trace={'stage':'unobserved'}
        a[7:]=np.clip(2*(hand-self.limits[7:,0])/(self.limits[7:,1]-self.limits[7:,0])-1,-1,1)
        self.t+=1
        return a[None].astype(np.float32)
