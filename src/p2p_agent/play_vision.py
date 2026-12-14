"""Code-as-policy visual geometry, using only rendered RGB and public cameras/FK."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from .vision import projection,triangulate,red_blob,three_view_calibration


def object_blob(image,calibration,frames=None):
    """Visible blue RGB contour; invalid on the untextured gray 073 images.

    This stage's material contract is explicit in public_spec. Red L-peg
    segmentation is not silently reused. No segmentation/depth product exists.
    """
    x=image.astype(float);mask=((x[:,:,2]>1.3*x[:,:,0])&(x[:,:,2]>1.12*x[:,:,1])&(x[:,:,2]>50)).astype(np.uint8)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contours=[c for c in contours if 8<cv2.contourArea(c)<15000]
    if not contours:return None
    filled=np.zeros_like(mask);cv2.drawContours(filled,contours,-1,1,-1)
    # A hand can split this scene's single blue tool into several visible pieces.
    # Discarding all but the largest piece changes the apparent object pose.
    ys,xs=np.nonzero(filled);coords=np.stack([xs,ys],1)
    return {'components':len(contours),'points':coords,'center':coords.mean(0),'mask':filled.astype(bool),'area':len(xs),'red_valid':red_blob(image) is not None,'clipped':bool(xs.min()<=1 or ys.min()<=1 or xs.max()>=image.shape[1]-2 or ys.max()>=image.shape[0]-2)}


def estimate_object(images,calibration,frames=None):
    blobs=[object_blob(im,c,frames) for im,c in zip(images,calibration)]
    ps=[projection(c)[0] for c in calibration];pairs=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        if blobs[i] is None or blobs[j] is None:continue
        # A frame edge truncates a silhouette in any camera, including fixed
        # cameras. Its visual hull is not a complete object measurement.
        if blobs[i]['clipped'] or blobs[j]['clipped']:continue
        c=triangulate([blobs[k]['center'] for k in [i,j]],[ps[k] for k in [i,j]])
        if np.isfinite(c).all() and abs(c[0])<.4 and abs(c[1])<.35 and .45<c[2]<1.05:pairs.append((i,j,c))
    if not pairs:return None,blobs
    estimates=[]
    for i,j,center in pairs:
        ranges=[np.arange(-.16,.161,.006),np.arange(-.16,.161,.006),np.arange(-.10,.101,.006)]
        grid=np.stack(np.meshgrid(*ranges,indexing='ij'),-1).reshape(-1,3)+center
        grid=grid[(grid[:,2]>.45)&(grid[:,2]<1.12)];hom=np.c_[grid,np.ones(len(grid))];valid=np.ones(len(grid),bool)
        for k in [i,j]:
            z=hom@ps[k].T;uv=np.rint(z[:,:2]/z[:,2:]).astype(int);h,w=blobs[k]['mask'].shape
            inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)&(z[:,2]>0);hit=np.zeros(len(grid),bool)
            hit[inside]=blobs[k]['mask'][uv[inside,1],uv[inside,0]];valid&=hit
        cloud=grid[valid]
        if not 16<len(cloud)<10000:continue
        mu=cloud.mean(0);_,s,v=np.linalg.svd(cloud-mu,full_matrices=False);local=(cloud-mu)@v.T;size=np.quantile(local,.97,axis=0)-np.quantile(local,.03,axis=0)
        if not(.02<size[0]<.35) or size[1]>.20:continue
        # PCA axis sign convention is public world reference, with temporal alignment later.
        if v[0,0]<0:v[0]*=-1
        if v[2,2]<0:v[2]*=-1
        v[1]=np.cross(v[2],v[0]);v[1]/=np.linalg.norm(v[1]);v[2]=np.cross(v[0],v[1]);rot=v.T
        estimates.append(dict(center=mu,rotation=rot,size=size,cloud=cloud,z_low=float(np.quantile(cloud[:,2],.1)),pair=[i,j],confidence=min(1.,len(cloud)/150),orientation_confidence=float(np.clip((s[1]-s[2])/max(s[0],1e-6)*5,0,1))))
    if not estimates:return None,blobs
    # Prefer fixed views when available; wrist is auxiliary when unobscured.
    estimates.sort(key=lambda e:(e['pair']==[0,1],e['confidence']),reverse=True)
    e=estimates[0];e['pair_disagreement_m']=float(max(np.linalg.norm(x['center']-e['center']) for x in estimates))
    e['confidence']*= (1. if e['pair']==[0,1] else np.exp(-max(0.,e['pair_disagreement_m']-.04)*10))
    e['clipped_views']=[b is not None and b['clipped'] for b in blobs]
    return e,blobs


class AsyncGeometry:
    """One in-flight RGB job per environment; no render/simulator access in worker."""
    def __init__(self,states):
        from concurrent.futures import ThreadPoolExecutor
        self.pool=ThreadPoolExecutor(max_workers=min(4,len(states)));self.jobs=[None]*len(states);self.frames=[None]*len(states)
    def poll(self,index,generation):
        job=self.jobs[index]
        if job is None or not job['future'].done():return None
        self.jobs[index]=None
        if job['generation']!=generation:return None
        e,blobs=job['future'].result()
        return dict(estimate=e,blobs=blobs,time_s=job['time_s'],frame=job['frame'],wrist=job['wrist'])
    def submit(self,index,state,packet):
        key=tuple(packet['camera_frame'][index].tolist());generation=int(packet['generation'][index])
        token=(generation,key)
        if self.jobs[index] is not None or self.frames[index]==token:return
        self.frames[index]=token
        q=packet.get('camera_qpos',packet['qpos'])[index];fk=state.kin.fk(q)
        cal=three_view_calibration(state.calibration,state.spec,fk)
        stamp=float(packet.get('camera_time_s',packet['time_s'])[index])
        self.jobs[index]=dict(future=self.pool.submit(estimate_object,packet['rgb'][index].copy(),cal,fk),generation=generation,time_s=stamp,frame=key,wrist=fk['iiwa14_link_7'].copy())
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
