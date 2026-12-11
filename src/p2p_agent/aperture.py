"""Monocular aperture estimates from RGB boundary and public 21 x 31 mm geometry.
No scene positions, depth, segmentation annotator or physics state is read.
"""
import numpy as np
import cv2
from scipy.ndimage import label
from scipy.optimize import least_squares
from .vision import projection,dark_hole_candidates

_CORNERS=np.array([[-.0105,-.0155,0],[.0105,-.0155,0],[.0105,.0155,0],[-.0105,.0155,0]])

def estimate_aperture(images,calibration,height_support=None):
    estimates=[]
    for camera,(rgb,c) in enumerate(zip(images,calibration)):
        x=rgb.astype(float)
        labs,_=label((x.mean(-1)<150)&((x.max(-1)-x.min(-1))<25))
        p,_,_=projection(c)
        for a in dark_hole_candidates(rgb,c):
            uv=np.rint(a['uv']).astype(int);j=labs[uv[1],uv[0]]
            if j==0:continue
            yy,xx=np.nonzero(labs==j)
            hull=cv2.convexHull(np.stack([xx,yy],1).astype('float32'))
            poly=cv2.approxPolyDP(hull,.07*cv2.arcLength(hull,True),True).reshape(-1,2)
            if len(poly)!=4:continue
            best=None
            for rev in (poly,poly[::-1]):
                for shift in range(4):
                    corners=np.roll(rev,shift,axis=0)
                    def residual(pos):
                        hp=np.c_[_CORNERS+pos,np.ones(4)]@p.T
                        return (hp[:,:2]/hp[:,2:]-corners).ravel()
                    zmin,zmax=(.52,.67) if height_support is None else height_support
                    sol=least_squares(residual,[0,0,(zmin+zmax)/2],bounds=([-.25,-.18,zmin],[.25,.18,zmax]),max_nfev=20)
                    err=float(np.sqrt(np.mean(residual(sol.x)**2)))
                    if best is None or err<best['reprojection_rmse_px']:
                        best={'opening_center':sol.x,'reprojection_rmse_px':err,'camera':camera,'pixels':len(xx)}
            b=best;pos=b['opening_center']
            # Known reset support plus an image-estimation margin. Reject bound-hitting fits.
            if b['reprojection_rmse_px']<(1.5 if height_support is not None else .8) and abs(pos[0])<.22 and abs(pos[1])<.13 and .535<pos[2]<.65:
                estimates.append(b)
    if not estimates:return None
    # Larger projected aperture provides more metric information at this resolution.
    best=min(estimates,key=lambda b:(b['reprojection_rmse_px']+.15)/np.sqrt(b['pixels']))
    best['candidate_count']=len(estimates)
    return best


def stereo_aperture_candidates(images,calibration):
    from .vision import triangulate
    import itertools
    cs=[dark_hole_candidates(im,c) for im,c in zip(images,calibration)]
    ps=[projection(c)[0] for c in calibration];result=[]
    for i,j in itertools.combinations(range(len(images)),2):
        for a in cs[i]:
            for b in cs[j]:
                pos=triangulate([a['uv'],b['uv']],[ps[i],ps[j]])
                if not(abs(pos[0])<.22 and abs(pos[1])<.13 and .535<pos[2]<.65):continue
                err=0.;ratios=[]
                for p,c in [(ps[i],a),(ps[j],b)]:
                    hp=p@np.r_[pos,1.];err+=np.linalg.norm(hp[:2]/hp[2]-c['uv'])
                    uv=np.c_[_CORNERS+pos,np.ones(4)]@p.T;uv=uv[:,:2]/uv[:,2:]
                    area=abs(cv2.contourArea(uv.astype('float32')))
                    ratios.append(c['area']/max(area,1.))
                if err<1.5 and all(.45<z<1.6 for z in ratios):
                    result.append({'opening_center':pos,'reprojection_error_px':float(err),'pair':[i,j],'area_ratios':ratios})
    return result
