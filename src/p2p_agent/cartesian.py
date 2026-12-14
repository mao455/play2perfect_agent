"""Direct Cartesian velocity command; generic bounded IK, no task controller."""
import numpy as np
from scipy.optimize import lsq_linear

def features(tracker,packet):
    return np.r_[tracker.features(packet),tracker.wrist[:3,:3].ravel()].astype(np.float32)

def tracking_limited_velocity(requested,actual,target):
    """Bound accumulator windup using only measured joints and issued targets.

    Healthy tracking (<0.04rad) is unchanged. A stalled joint's target cannot
    keep running away from the encoder; the native delay/smoothing stay intact.
    """
    drift=np.asarray(target)-np.asarray(actual)
    excess=np.sign(drift)*np.maximum(abs(drift)-.04,0.)
    return np.clip(np.asarray(requested)-5.*excess,-.15,.15)

class CartesianAdapter:
    scale=np.array([.08,.08,.08,.4,.4,.4])
    def __init__(self,kin,limits,synergy=False):
        self.kin=kin;self.limits=np.asarray(limits);self.synergy=synergy
        names=kin.names[7:];fingers=['thumb','index','middle','ring','pinky']
        self.groups=[[i for i,n in enumerate(names) if (n=='left_thumb_IP' if f=='thumb' else f in n and any(v in n for v in ['MCP_FE','PIP','DIP']))] for f in fingers]
        self.label_groups=[g.copy() for g in self.groups]
        self.groups[0]=[i for i,n in enumerate(names) if n=='left_thumb_IP' or ('thumb' in n and 'MCP_FE' in n)]
    def compress(self,action28):
        z=np.asarray(action28);hand=self.limits[7:,0]+.5*(z[6:]+1)*np.diff(self.limits[7:],axis=1)[:,0]
        return np.r_[z[:6],z[6],*[np.clip(np.mean(hand[g])/.6-1,-1,1) for g in self.label_groups]].astype(np.float32)
    def decode_hand(self,z):
        if not self.synergy:return np.asarray(z[6:])
        hand=np.zeros(22);hand[0]=self.limits[7,0]+.5*(z[6]+1)*(self.limits[7,1]-self.limits[7,0])
        for i,g in enumerate(self.groups):hand[g]=.6*(z[7+i]+1)
        return np.clip(2*(hand-self.limits[7:,0])/np.diff(self.limits[7:],axis=1)[:,0]-1,-1,1)
    def command(self,physical_action,q):
        q=np.asarray(q,dtype=float);z=np.asarray(physical_action);_,j=self.kin.wrist_jacobian(q)
        desired=z[:6]*self.scale;weight=np.diag([5.,5.,5.,1.,1.,1.])
        low=np.maximum(-.15,(self.limits[:7,0]+.005-q[:7])*2)
        high=np.minimum(.15,(self.limits[:7,1]-.005-q[:7])*2);low=np.minimum(low,high-1e-6)
        dq=lsq_linear(np.r_[weight@j,.03*np.eye(7)],np.r_[weight@desired,np.zeros(7)],bounds=(low,high),tol=1e-5,method=getattr(self,"solver_method","trf")).x
        return np.r_[np.clip(dq/.15,-1,1),self.decode_hand(z)].astype(np.float32)
    def label(self,native_action,q):
        _,j=self.kin.wrist_jacobian(np.asarray(q,dtype=float))
        return np.r_[np.clip((j@(.15*native_action[:7]))/self.scale,-1,1),native_action[7:]].astype(np.float32)
