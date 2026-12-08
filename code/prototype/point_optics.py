"""Archived optical kernels, independent of the old recording tools."""
import cv2
import numpy as np

class CoreReader:
    def __init__(self,width,height):
        self.scale=width/1280.
        self.side=round(144*self.scale)
        self.origin=np.array([width//2-self.side,height//2-self.side])
        y,x=np.mgrid[:2*self.side,:2*self.side]
        self.x=x;self.y=y
        self.allowed=np.hypot(x-self.side,y-self.side)<86*self.scale

    def find(self,image):
        x,y=self.origin
        roi=image[y:y+2*self.side,x:x+2*self.side]
        if roi.shape!=self.x.shape:return None
        # Smooth at half resolution, preserving the native image coordinate convention.
        half=cv2.resize(roi,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA).astype(np.float32)
        scores=[];peaks=[]
        allow=self.allowed[::2,::2]
        for inner,outer in [(3.,10.),(5.,14.),(7.,18.)]:
            narrow=cv2.GaussianBlur(half,(0,0),inner*self.scale)
            broad=cv2.GaussianBlur(half,(0,0),outer*self.scale)
            field=narrow-broad
            _,value,_,at=cv2.minMaxLoc(field,mask=allow.astype(np.uint8))
            if value<1.6:return None
            scores.append(field/value);peaks.append(at)
        ref=np.median(peaks,axis=0)
        if np.max(np.linalg.norm(np.asarray(peaks)-ref,axis=1))>7.5*self.scale:return None
        saliency=np.mean(scores,axis=0)
        _,best,_,pos=cv2.minMaxLoc(saliency,mask=allow.astype(np.uint8))
        yy,xx=np.ogrid[:half.shape[0],:half.shape[1]]
        away=allow&((xx-pos[0])**2+(yy-pos[1])**2>(19*self.scale)**2)
        second=float(saliency[away].max())
        if second>.80*best:return None
        seed=np.array(pos)*2+.5
        radius=round(45*self.scale);ix,iy=np.rint(seed).astype(int)
        sub=roi[iy-radius:iy+radius+1,ix-radius:ix+radius+1]
        yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
        smooth=cv2.GaussianBlur(sub.astype(np.float32),(0,0),2.6*self.scale)
        dist=np.hypot(xx,yy)/self.scale
        ann=(dist>30)&(dist<42)
        design=np.c_[xx[ann],yy[ann],np.ones(ann.sum())]
        coef=np.linalg.lstsq(design,smooth[ann],rcond=None)[0]
        diff=smooth-(coef[0]*xx+coef[1]*yy+coef[2])
        peak=np.percentile(diff[dist<12],85)
        if peak<2.5:return None
        active=(diff>=.42*peak)&(dist<=31)
        count,labels,stats,_=cv2.connectedComponentsWithStats(active.astype(np.uint8),8)
        if count<2:return None
        j=int(labels[radius,radius])
        if j==0:return None
        chosen=labels==j
        area=int(stats[j,cv2.CC_STAT_AREA]);eqr=np.sqrt(area/np.pi)
        if not (4*self.scale<=eqr<=27*self.scale):return None
        weights=np.maximum(0,diff[chosen]-.3*peak)
        centre=np.array([np.average(xx[chosen],weights=weights),np.average(yy[chosen],weights=weights)])
        az=np.mod(np.arctan2(yy,xx),2*np.pi)
        sector=[np.median(diff[ann&(az>=k*np.pi/4)&(az<(k+1)*np.pi/4)]) for k in range(8)]
        if np.count_nonzero(np.array(sector)<.55*peak)<6:return None
        # Verify local support is a compact area, e.g. not a single bright stripe.
        cov=np.cov(np.stack((xx[chosen],yy[chosen])),aweights=weights)
        eig=np.linalg.eigvalsh(cov)
        if eig[0]<=0 or eig[-1]/eig[0]>3.5:return None
        uv=centre+np.array([ix,iy])+self.origin
        return dict(uv=uv.tolist(),equiv_radius_px=float(eqr),area_px=area,contrast_dn=float(peak),
                    competitor_ratio=second/best,cross_scale_spread_px=float(2*np.max(np.linalg.norm(np.asarray(peaks)-ref,axis=1))))

def half(frame):
    return cv2.cvtColor(cv2.resize(frame, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

def highpass(im):
    return im.astype('float32')-cv2.GaussianBlur(im.astype('float32'),(0,0),3)

class PointProbe:
    """Run the archived bright-core detector with an optional neutral search seed.

    The result is an image-space feature and raw detector diagnostics. Missing
    evidence is returned as None. No command or pressure decision is made here.
    """

    def __init__(self, reader, neutral_uv=None):
        self.reader = reader
        self.neutral_uv = None if neutral_uv is None else np.asarray(neutral_uv, dtype=float)
        if self.neutral_uv is not None:
            if self.neutral_uv.shape != (2,) or not np.isfinite(self.neutral_uv).all():
                raise ValueError("neutral_uv must contain two finite native image coordinates")
            self.reader.origin = np.rint(self.neutral_uv).astype(int) - self.reader.side

    def observe(self, gray):
        point = self.reader.find(gray)
        if point is None:
            return None
        if self.neutral_uv is None:
            return point
        return dict(point, delta_uv_px=(np.asarray(point["uv"]) - self.neutral_uv).tolist())
