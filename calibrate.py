"""First-photon pilot inversion, shared timing profile, and risk tensors."""
import argparse

import numpy as np
from scipy.special import gammaincc,ndtr

from generate import SPLITS
from optics import (DATA,PILOT_EDGES,PIXELS,GATES,NA,NWL,
                    calibration_delay,masses)
from risk import score_pair,pmf,risk_from_pmf

CLOCKS=np.linspace(-1.78,2.68,18)
TAILS=np.array([.71,1.28,2.,3.15,4.95,7.6,10.9])
SIGMA=.36
RIDGE=.00018
CHUNK=144


def invert(pilot,dark,on,off,raw=False):
    y=pilot[...,:-1].astype(float)
    s=on*PIXELS
    risk=s-(np.cumsum(y,axis=-1)-y)
    fraction=(y+.5)/(risk+1.)
    p_dark=(dark+.5)/(off*PIXELS+1.)
    span=PILOT_EDGES[-1]-PILOT_EDGES[0]
    w=np.diff(PILOT_EDGES)
    if raw:
        arrival=y/on
        b=dark/(off*span)
    else:
        arrival=-PIXELS*np.log1p(-fraction)
        b=-PIXELS*np.log1p(-p_dark)/span
    signal=arrival-b[...,None]*w
    var=PIXELS**2*fraction/(np.maximum(risk,1.)*(1-fraction))
    vdark=PIXELS**2*p_dark/(off*PIXELS*(1-p_dark)*span**2)
    weights=1/(var+vdark[...,None]*w**2+.10**2)
    weights=np.where(risk>=4,weights,0.)
    return signal,b,weights


def weighted_two_terms(p,t,s,w):
    """Nonnegative two-amplitude least squares over all shape proposals."""
    yy=np.sum(w*s*s,axis=-1)
    g11=np.sum(w*p*p,axis=-1)+RIDGE
    g22=np.sum(w*t*t,axis=-1)+RIDGE
    g12=np.sum(w*p*t,axis=-1)
    u=np.sum(w*p*s,axis=-1)
    v=np.sum(w*t*s,axis=-1)
    det=g11*g22-g12*g12
    x=(g22*u-g12*v)/det
    z=(g11*v-g12*u)/det
    xi=np.maximum(0.,u/g11)
    zi=np.maximum(0.,v/g22)
    obj_x=yy-xi*u
    obj_z=yy-zi*v
    obj_full=np.where((x>=0)&(z>=0),yy-x*u-z*v,np.inf)
    interior=obj_full<=np.minimum(obj_x,obj_z)
    prompt=np.where(interior,x,np.where(obj_x<=obj_z,xi,0.))
    diffuse=np.where(interior,z,np.where(obj_x>obj_z,zi,0.))
    cost=np.minimum(obj_full,np.minimum(obj_x,obj_z))
    return prompt,diffuse,cost


def fitting(length,signal,bg,weight,shared=True):
    centre=calibration_delay(length)[...,None]+CLOCKS
    x=(PILOT_EDGES-centre[...,None])
    p=np.diff(ndtr(x/SIGMA),axis=-1)[...,None,:]
    y=np.maximum(x[...,None,:]-.34,0.)/TAILS[None,None,None,:,None]
    t=-np.diff(gammaincc(2.,y),axis=-1)
    a,b,e=weighted_two_terms(p,t,signal[...,None,None,:],weight[...,None,None,:])
    tail=e.argmin(axis=-1)
    clo=np.min(e,axis=-1)
    summed=clo.sum(axis=1)
    best=summed.argmin(axis=-1)
    n=len(length)
    if shared:
        clock=np.broadcast_to(best[:,None],(n,NWL))
    else:
        clock=clo.argmin(axis=-1)
    per=np.arange(n)[:,None]
    colours=np.arange(NWL)[None,:]
    cols=(per,colours,clock,tail[per,colours,clock])
    first,second=np.partition(summed,1,axis=-1)[:,:2].T
    shape=TAILS[cols[3]]
    dates=centre[per,colours,clock]
    state=dict(prompt=a[cols],tail=b[cols],slow=np.zeros_like(b[cols]),centre=dates,
               theta=shape,theta_slow=shape,sigma=np.full_like(shape,SIGMA),
               slow_delay=np.zeros((n,1)),background=bg)
    return state,e[cols],np.maximum(second-first,0.)


def flatten(a):
    return a.reshape((a.shape[0],NA)+a.shape[3:])


def run(d,ablation=True):
    n=len(d["id"])
    out=[]
    for start in range(0,n,CHUNK):
        sl=slice(start,start+CHUNK)
        p=d["pilot"][sl]
        q=d["dark"][sl]
        on,off=int(d["on"]),int(d["off"])
        s,dark,w=invert(p,q,on,off)
        scene,cost,margin=fitting(d["length"][sl],s,dark,w)
        x,bg,remote=masses(scene)
        truth,dark_truth=d["truth"][sl],d["noise"][sl]
        pred,deploy,bayes,r=score_pair(truth,dark_truth,x,bg)
        # Depth and background cannot appear as latent input variables.
        # All features here are functions of inferred range or the pilot captures.
        narrow=np.column_stack([
            d["length"][sl]/22.,np.log1p(margin),
            (np.sign(s)*np.log1p(np.abs(s))).reshape(len(p),-1),
            np.log1p(dark),np.log1p(scene["prompt"]),np.log1p(scene["tail"]),
            np.log1p(scene["theta"]),scene["centre"],np.log1p(np.maximum(cost,0.)),
            p[...,-1]/(PIXELS*on),
        ])
        item=dict(features=narrow,estimated=flatten(pred),end_to_end=flatten(deploy),
                  oracle=flatten(bayes),rules=flatten(r),x=x,noise=bg,
                  prompt=scene["prompt"],tail=scene["tail"],theta=scene["theta"],
                  centre=scene["centre"],background=scene["background"],
                  wrap_bias=remote)
        if ablation:
            raw_signal,raw_bg,raw_w=invert(p,q,on,off,raw=True)
            raw,_,_=fitting(d["length"][sl],raw_signal,raw_bg,raw_w)
            ra,rb,_=masses(raw)
            rpred,rend,_,_=score_pair(truth,dark_truth,ra,rb)
            item["raw_pred"]=flatten(rpred)
            item["raw_deploy"]=flatten(rend)
            independent,_,_=fitting(d["length"][sl],s,dark,w,shared=False)
            ia,ib,_=masses(independent)
            ipred,iend,_,_=score_pair(truth,dark_truth,ia,ib)
            item["indep_pred"]=flatten(ipred)
            item["indep_deploy"]=flatten(iend)
            nogap=pmf(x,bg,include_history=False)
            npred=risk_from_pmf(nogap)
            nend=risk_from_pmf(pmf(truth,dark_truth),nogap[...,1,:]>nogap[...,0,:])
            item["memoryless_pred"]=flatten(npred)
            item["memoryless_deploy"]=flatten(nend)
        out.append(item)
    return {k:np.concatenate([f[k] for f in out],axis=0) for k in out[0]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("splits",nargs="*",default=list(SPLITS))
    args=parser.parse_args()
    for name in args.splits:
        with np.load(DATA/f"scenes_{name}.npz") as f:
            d=dict(f)
        record=run(d,ablation=name not in ("train","valid"))
        z=np.argmin(record["estimated"],axis=-1)
        delta=record["end_to_end"]
        print(name,"joint",round(float(np.mean(delta[np.arange(len(z)),z])),5),
              "ideal action under estimated decision",round(float(delta.min(axis=-1).mean()),5),
              "oracle",round(float(record["oracle"].min(axis=-1).mean()),5),flush=True)
        np.savez_compressed(DATA/f"fitted_{name}.npz",**record)


if __name__=="__main__":
    main()
