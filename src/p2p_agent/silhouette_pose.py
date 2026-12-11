"""Experimental public L geometry fit directly to three legal RGB images."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt,map_coordinates
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .vision import red_blob,projection

def model_points():
    grids=np.meshgrid(np.linspace(-.125,.125,35),np.linspace(-.015,.015,5),np.linspace(-.01,.01,3),indexing='ij')
    main=np.stack(grids,-1).reshape(-1,3)
    grids=np.meshgrid(np.linspace(.105,.125,3),np.linspace(-.015,.065,11),np.linspace(-.01,.01,3),indexing='ij')
    return np.r_[main,np.stack(grids,-1).reshape(-1,3)]

def fit_rgb_pose(images,calibration,initial):
    model=model_points();views=[]
    for im,c in zip(images,calibration):
        b=red_blob(im)
        if b is None:continue
        pts=b['points'][::max(1,len(b['points'])//150)]
        x=im.astype(float);occ=(x.mean(-1)>200)&(np.ptp(x,axis=-1)<35)
        allowed=b['mask']|occ
        distance=distance_transform_edt(~allowed)
        views.append((projection(c)[0],pts,distance,im.shape))
    if len(views)<2:return None
    best=None
    for flip in [np.eye(3),Rotation.from_euler('x',np.pi).as_matrix(),Rotation.from_euler('z',np.pi).as_matrix(),Rotation.from_euler('y',np.pi).as_matrix()]:
        base=initial[:3,:3]@flip
        def residual(x):
            rot=Rotation.from_rotvec(x[3:]).as_matrix()@base
            xyz=model@rot.T+initial[:3,3]+x[:3];hom=np.c_[xyz,np.ones(len(xyz))];res=[]
            for p,pixels,dist,shape in views:
                a=hom@p.T;uv=a[:,:2]/np.maximum(a[:,2:],1e-3)
                # Red pixels must be explained by the public model; white hand can hide it.
                backward=cKDTree(uv).query(pixels)[0]
                forward=map_coordinates(dist,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=20.)
                res.extend([np.minimum(backward,20),.35*np.minimum(forward[::3],20)])
            return np.concatenate(res)
        sol=least_squares(residual,np.zeros(6),bounds=([- .08]*3+[-1.2]*3,[.08]*3+[1.2]*3),max_nfev=45,loss='soft_l1',f_scale=2.,diff_step=1e-4)
        score=float(np.sqrt(np.mean(residual(sol.x)**2)))
        if best is None or score<best['rgb_rmse_px']:
            t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(sol.x[3:]).as_matrix()@base;t[:3,3]=initial[:3,3]+sol.x[:3]
            best={'transform':t,'rgb_rmse_px':score,'views':len(views)}
    return best
