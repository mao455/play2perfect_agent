"""Direct Cartesian velocity command; generic bounded IK, no task controller."""
import numpy as np
from scipy.optimize import lsq_linear

def features(tracker,packet):
    return np.r_[tracker.features(packet),tracker.wrist[:3,:3].ravel()].astype(np.float32)

class CartesianAdapter:
    scale=np.array([.08,.08,.08,.4,.4,.4])
    def __init__(self,kin,limits):self.kin=kin;self.limits=np.asarray(limits)
    def command(self,physical_action,q):
        q=np.asarray(q,dtype=float);z=np.asarray(physical_action);_,j=self.kin.wrist_jacobian(q)
        desired=z[:6]*self.scale;weight=np.diag([5.,5.,5.,1.,1.,1.])
        low=np.maximum(-.15,(self.limits[:7,0]+.005-q[:7])*2)
        high=np.minimum(.15,(self.limits[:7,1]-.005-q[:7])*2);low=np.minimum(low,high-1e-6)
        dq=lsq_linear(np.r_[weight@j,.03*np.eye(7)],np.r_[weight@desired,np.zeros(7)],bounds=(low,high),tol=1e-5).x
        return np.r_[np.clip(dq/.15,-1,1),z[6:]].astype(np.float32)
    def label(self,native_action,q):
        _,j=self.kin.wrist_jacobian(np.asarray(q,dtype=float))
        return np.r_[np.clip((j@(.15*native_action[:7]))/self.scale,-1,1),native_action[7:]].astype(np.float32)
