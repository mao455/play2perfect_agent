"""RGB estimate from the public receiver's 80 mm square top face."""
import numpy as np
import cv2
from scipy.ndimage import label,binary_fill_holes
from scipy.optimize import least_squares
from .vision import dark_hole_candidates,projection

_TOP=np.array([[-.04,-.04,0],[.04,-.04,0],[.04,.04,0],[-.04,.04,0]])

def estimate_receiver_top(images,calibration,height_support=None):
    found=[]
    for camera,(rgb,c) in enumerate(zip(images,calibration)):
        x=rgb.astype(float);gray=x.mean(-1);p,_,_=projection(c);apertures=dark_hole_candidates(rgb,c)
        seen=set()
        for threshold in (185,195,205,215):
            labs,n=label((gray>threshold)&(np.ptp(x,axis=-1)<30))
            for a in apertures:
                lo=a['bbox'][:2];hi=a['bbox'][2:];ring=labs[max(0,lo[1]-4):hi[1]+5,max(0,lo[0]-4):hi[0]+5]
                for component in np.unique(ring):
                    if component==0:continue
                    mask=labs==component;count=int(mask.sum())
                    if not 150<count<15000:continue
                    uv=np.rint(a['uv']).astype(int)
                    if not binary_fill_holes(mask)[uv[1],uv[0]]:continue
                    yy,xx=np.nonzero(mask)
                    if min(xx.min(),yy.min())<1 or xx.max()>rgb.shape[1]-2 or yy.max()>rgb.shape[0]-2:continue
                    signature=(int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max()))
                    if signature in seen:continue
                    seen.add(signature)
                    pts=np.stack([xx,yy],1).astype(float)
                    pts=np.concatenate([pts+[dx,dy] for dx in (-.5,.5) for dy in (-.5,.5)]).astype('float32')
                    hull=cv2.convexHull(pts);poly=cv2.approxPolyDP(hull,.025*cv2.arcLength(hull,True),True).reshape(-1,2)
                    if len(poly)!=4:continue
                    best=None
                    for rev in (poly,poly[::-1]):
                        for shift in range(4):
                            pixels=np.roll(rev,shift,axis=0)
                            def residual(pos):
                                hp=np.c_[_TOP+pos,np.ones(4)]@p.T
                                return (hp[:,:2]/hp[:,2:]-pixels).ravel()
                            zmin,zmax=(.48,.7) if height_support is None else height_support
                            sol=least_squares(residual,[0,0,(zmin+zmax)/2],bounds=([-.25,-.18,zmin],[.25,.18,zmax]),max_nfev=25)
                            err=float(np.sqrt(np.mean(residual(sol.x)**2)))
                            if best is None or err<best['reprojection_rmse_px']:best={'opening_center':sol.x,'reprojection_rmse_px':err,'camera':camera,'pixels':count,'threshold':threshold}
                    b=best;pos=b['opening_center']
                    if b['reprojection_rmse_px']<1.5 and abs(pos[0])<.21 and abs(pos[1])<.12 and .53<pos[2]<.65:found.append(b)
    if not found:return None
    return min(found,key=lambda b:(b['reprojection_rmse_px']+.3)/np.sqrt(b['pixels']))
