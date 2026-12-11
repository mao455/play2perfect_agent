"""Public L-peg geometry fitted to a point set reconstructed only from RGB."""
import itertools
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def fit_lpeg(cloud):
    pts=np.asarray(cloud,float)
    if len(pts)<100:return None
    pts=pts[::max(1,len(pts)//400)]
    mu=pts.mean(0);_,_,vt=np.linalg.svd(pts-mu,full_matrices=False)
    grid=np.meshgrid(np.linspace(-.125,.125,27),np.linspace(-.015,.015,4),np.linspace(-.01,.01,3),indexing='ij')
    main=np.stack(grid,-1).reshape(-1,3)
    grid=np.meshgrid(np.linspace(.105,.125,3),np.linspace(-.015,.065,9),np.linspace(-.01,.01,3),indexing='ij')
    model=np.r_[main,np.stack(grid,-1).reshape(-1,3)]
    tree=cKDTree(pts);best=None
    for signs in itertools.product([-1.,1.],repeat=3):
        rot=vt.T@np.diag(signs)
        if np.linalg.det(rot)<0:continue
        origin=mu-rot@model.mean(0)
        def residual(x):
            rr=Rotation.from_rotvec(x[3:]).as_matrix()@rot
            pred=model@rr.T+origin+x[:3]
            forward=tree.query(pred)[0]
            backward=cKDTree(pred).query(pts)[0]
            return np.r_[np.minimum(forward,.04),np.minimum(backward,.04)]
        sol=least_squares(residual,np.zeros(6),max_nfev=25,diff_step=1e-4,loss='soft_l1',f_scale=.008)
        cost=float(np.sqrt(np.mean(residual(sol.x)**2)))
        if best is None or cost<best['fit_rmse_m']:
            t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(sol.x[3:]).as_matrix()@rot;t[:3,3]=origin+sol.x[:3]
            best={'transform':t,'fit_rmse_m':cost}
    return best
