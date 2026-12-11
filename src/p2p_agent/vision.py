"""Geometry estimated only from RGB and static calibration."""
import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

def red_blob(rgb):
    x=rgb.astype(float)
    mask=(x[...,0]>x[...,1]+25)&(x[...,0]>x[...,2]+20)&(x[...,0]>65)&(np.abs(x[...,1]-x[...,2])<30)
    labs,n=label(mask)
    if not n:return None
    sizes=np.bincount(labs.ravel());sizes[0]=0;mask=(sizes[labs]>=8)
    y,x=np.nonzero(mask)
    if len(x)<8:return None
    coords=np.stack([x,y],1)
    return {'center':coords.mean(0),'points':coords,'area':len(x),'mask':mask}

def projection(calib):
    c=calib[0]
    world_to_gl=np.asarray(c['cameraViewTransform']).reshape(4,4).T
    w,h=c['renderProductResolution'];fx=c['cameraFocalLength']/c['cameraAperture'][0]*w
    K=np.array([[fx,0,w/2],[0,fx,h/2],[0,0,1.]])
    view=np.diag([1.,-1.,-1.,1.])@world_to_gl
    return K@view[:3],K,view

def triangulate(pixels,projections):
    a=[]
    for uv,p in zip(pixels,projections):
        a.extend([uv[0]*p[2]-p[0],uv[1]*p[2]-p[1]])
    _,_,v=np.linalg.svd(a);x=v[-1];return x[:3]/x[3]

def estimate_center(images,calibration):
    blobs=[red_blob(x) for x in images[:2]]
    if any(b is None for b in blobs):return None
    ps=[projection(c)[0] for c in calibration[:2]]
    return triangulate([b['center'] for b in blobs],ps)

def estimate_bar(images,calibration):
    blobs=[red_blob(x) for x in images[:2]]
    if any(b is None for b in blobs):return None
    ps=[projection(c)[0] for c in calibration[:2]]
    center=triangulate([b['center'] for b in blobs],ps)
    if not np.isfinite(center).all():return None
    grids=np.meshgrid(np.arange(-.18,.181,.006),np.arange(-.18,.181,.006),np.arange(-.12,.121,.006),indexing='ij')
    xyz=np.stack(grids,-1).reshape(-1,3)+center
    xyz=xyz[(xyz[:,2]>.40)&(xyz[:,2]<1.1)]
    valid=np.ones(len(xyz),dtype=bool)
    hom=np.c_[xyz,np.ones(len(xyz))]
    for b,p in zip(blobs,ps):
        uvz=hom@p.T;uv=np.rint(uvz[:,:2]/uvz[:,2:]).astype(int)
        h,w=b['mask'].shape
        inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)&(uvz[:,2]>0)
        hits=np.zeros(len(xyz),dtype=bool);hits[inside]=b['mask'][uv[inside,1],uv[inside,0]]
        valid&=hits
    hull=xyz[valid]
    if len(hull)<12:return None
    mu=hull.mean(0);_,_,v=np.linalg.svd(hull-mu,full_matrices=False);axis_3d=v[0].copy();axis=v[0].copy()
    axis[2]=0
    if np.linalg.norm(axis)<.1:return None
    axis/=np.linalg.norm(axis)
    ts=(hull-mu)@axis;mid=(np.quantile(ts,.03)+np.quantile(ts,.97))/2
    section=hull[np.abs(ts-mid)<.025]
    grasp=section.mean(0) if len(section)>3 else mu
    return {'center':grasp,'axis':axis,'voxels':len(hull),'span':np.ptp(ts),
        'area':[b['area'] for b in blobs],'z_low':float(np.quantile(hull[:,2],.05)),'z_high':float(np.quantile(hull[:,2],.95)),'cloud_rgb':hull,'axis_3d':axis_3d}


def dark_hole_candidates(rgb,calibration):
    x=rgb.astype(float);gray=x.mean(-1)
    mask=(gray<150)&((x.max(-1)-x.min(-1))<25)
    labs,n=label(mask);p,k,v=projection(calibration);result=[]
    inv=np.linalg.inv(v);eye=inv[:3,3]
    for j in range(1,n+1):
        yy,xx=np.nonzero(labs==j)
        if not 10<=len(xx)<=1100:continue
        lo=np.array([xx.min(),yy.min()]);hi=np.array([xx.max(),yy.max()])
        if np.any(lo<2) or hi[0]>=rgb.shape[1]-2 or hi[1]>=rgb.shape[0]-2:continue
        width,height=hi-lo+1
        if width/height<.25 or width/height>4 or len(xx)/(width*height)<.25:continue
        uv=np.array([xx.mean(),yy.mean()])
        ray=inv[:3,:3]@np.linalg.solve(k,np.r_[uv,1.])
        if abs(ray[2])<1e-5:continue
        projected=eye+ray*((.59-eye[2])/ray[2])
        if abs(projected[0])>.24 or abs(projected[1])>.16:continue
        ring=gray[max(0,lo[1]-3):hi[1]+4,max(0,lo[0]-3):hi[0]+4]
        contrast=np.quantile(ring,.8)-gray[yy,xx].mean()
        if contrast<25:continue
        result.append({'uv':uv,'area':len(xx),'contrast':contrast,'bbox':np.r_[lo,hi]})
    return result

def estimate_hole(images,calibration):
    candidates=[dark_hole_candidates(im,c) for im,c in zip(images[:2],calibration[:2])]
    ps=[projection(c)[0] for c in calibration[:2]];choices=[]
    for a in candidates[0]:
        for b in candidates[1]:
            xyz=triangulate([a['uv'],b['uv']],ps)
            if not(abs(xyz[0])<.23 and abs(xyz[1])<.14 and .54<xyz[2]<.64):continue
            projected=[p@np.r_[xyz,1.] for p in ps]
            error=sum(np.linalg.norm(x[:2]/x[2]-c['uv']) for x,c in zip(projected,[a,b]))
            if error<4:choices.append((error,xyz,a,b))
    if not choices:return None
    error,xyz,a,b=min(choices,key=lambda x:x[0])
    return {'opening_center':xyz,'reprojection_error_px':error,'candidate_pairs':len(choices)}

def three_view_calibration(calibration,spec,frames):
    """Wrist optical extrinsics derived exclusively from public mount and encoder FK."""
    import copy
    c=copy.deepcopy(calibration);mount=spec['rig']['wrist']
    t=np.eye(4);t[:3,3]=mount['pos_parent_m'];q=np.array(mount['quat_parent_ros_wxyz'])
    t[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
    world_from_ros=frames['iiwa14_link_7']@t
    world_from_gl=world_from_ros@np.diag([1.,-1.,-1.,1.])
    c[2][0]['cameraViewTransform']=np.linalg.inv(world_from_gl).T.reshape(-1).tolist()
    return c

def estimate_bar_three(images,calibration):
    candidates=[]
    for pair in [(0,1),(0,2),(1,2)]:
        e=estimate_bar([images[i] for i in pair],[calibration[i] for i in pair])
        if e is None or not(.17<e['span']<.35) or not(100<e['voxels']<5000):continue
        # Confidence is based on visible reconstructed volume/extent, not success or truth.
        e['pair']=pair
        e['confidence']=min(e['voxels']/1500,1.)*min(e['span']/.23,1.)
        candidates.append(e)
    if not candidates:return None
    best=max(candidates,key=lambda e:e['confidence'])
    best['pair_centers']=[e['center'].tolist() for e in candidates]
    best['pair_disagreement_m']=float(max(np.linalg.norm(e['center']-best['center']) for e in candidates))
    return best
