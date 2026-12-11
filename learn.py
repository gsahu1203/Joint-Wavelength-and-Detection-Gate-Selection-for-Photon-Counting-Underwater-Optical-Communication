"""Pilot-conditioned bounded action-risk correction with matched circuit controls."""
import json

import numpy as np
from scipy.special import expit,logit

from optics import NA,DATA

MODES=("hybrid","dense","fourier","separable")
SEEDS=(19757,46219,81553)
EPOCHS=65
PATIENCE=12
CAP=2.5
EPS=1e-5


def qfeatures(a,t):
    """Exact Pauli expectations of an Ry product state and diagonal ZZ triangle."""
    c=np.cos(a)
    s=np.sin(a)
    co=np.cos(t)
    si=np.sin(t)
    xi,yi=[],[]
    for i,j,k,x,y in [(0,1,2,0,2),(1,0,2,0,1),(2,0,1,2,1)]:
        left=c[:,j]*si[x]
        right=c[:,k]*si[y]
        xi.append(s[:,i]*(co[x]*co[y]-left*right))
        yi.append(s[:,i]*(co[x]*right+co[y]*left))
    return np.column_stack([*xi,*yi,c.prod(axis=1)])


def Fourier(a,t):
    m=np.column_stack([a,a[:,0]+a[:,1],a[:,1]-a[:,2],a[:,2]+a[:,0],a.sum(axis=1)])
    return np.cos(m+t)


def derivatives(a,t,f):
    eps=1e-22
    da,dt=[],[]
    for j in range(3):
        z=a.astype(complex)
        z[:,j]+=1j*eps
        da.append(f(z,t).imag/eps)
    for j in range(len(t)):
        z=t.astype(complex)
        z[j]+=1j*eps
        dt.append(f(a,z).imag/eps)
    return np.stack(da,axis=1),np.stack(dt,axis=1)


class Model:
    def __init__(self,inputs,mode,seed):
        rng=np.random.default_rng(seed)
        self.mode=mode
        self.k={}
        def layer(name,n,m,scale=1.):
            self.k[name+"W"]=rng.normal(0,scale/np.sqrt(n),(n,m))
            self.k[name+"b"]=np.zeros(m)
        layer("h1",inputs,48)
        layer("h2",48,32)
        layer("encode",32,3)
        if mode=="dense":
            layer("extra",3,7)
        if mode=="fourier":
            self.k["theta"]=rng.normal(0,.21,7)
        if mode=="hybrid":
            self.k["theta"]=np.array([.57,.85,-.61])
        layer("fuse",39,31)
        layer("out",31,NA,.07)

    def forward(self,x,cache=False):
        k=self.k
        h1=np.tanh(x@k["h1W"]+k["h1b"])
        h2=np.tanh(h1@k["h2W"]+k["h2b"])
        en=np.tanh(h2@k["encodeW"]+k["encodeb"])
        a=np.pi*en
        if self.mode=="dense":
            z=np.tanh(a@k["extraW"]+k["extrab"])
        elif self.mode=="fourier":
            z=Fourier(a,k["theta"])
        else:
            z=qfeatures(a,k.get("theta",np.zeros(3)))
        combined=np.column_stack((h2,z))
        deep=np.tanh(combined@k["fuseW"]+k["fuseb"])
        output=np.tanh(deep@k["outW"]+k["outb"])
        if cache:
            return CAP*output,(x,h1,h2,en,a,z,combined,deep,output)
        return CAP*output

    def backward(self,state,loss_gradient):
        x,h1,h2,en,a,z,combined,deep,out=state
        k=self.k
        result={}
        def linear(name,src,step):
            result[name+"W"]=src.T@step
            result[name+"b"]=step.sum(axis=0)
            return step@k[name+"W"].T
        d=linear("out",deep,loss_gradient*CAP*(1-out**2))
        dcombined=linear("fuse",combined,d*(1-deep**2))
        d2,dz=dcombined[:,:32],dcombined[:,32:]
        if self.mode=="dense":
            da=linear("extra",a,dz*(1-z*z))
        else:
            t=k.get("theta",np.zeros(3))
            func=Fourier if self.mode=="fourier" else qfeatures
            da_all,dt=derivatives(a,t,func)
            da=np.einsum("njk,nk->nj",da_all,dz)
            if "theta" in k:
                result["theta"]=np.einsum("njk,nk->j",dt,dz)
        d2=d2+linear("encode",h2,da*np.pi*(1-en**2))
        d1=linear("h2",h1,d2*(1-h2*h2))
        linear("h1",x,d1*(1-h1*h1))
        return result

    def load(self,filename):
        with np.load(filename) as f:
            self.k={name:f[name] for name in f.files}


def read(name):
    with np.load(DATA/f"fitted_{name}.npz") as f:
        return dict(f)


def log_odds(r):
    return logit(np.clip(r,EPS,1-EPS))


def features(d,mean,sd):
    return np.clip((d["features"]-mean)/np.maximum(sd,1e-6),-7,7)


def fit(mode,seed,train,valid):
    x,p,r=train
    xv,pv,rv=valid
    w=.28+.72*np.exp(-(r-r.min(axis=1,keepdims=True))/.065)
    model=Model(x.shape[1],mode,seed)
    v1={k:np.zeros_like(a) for k,a in model.k.items()}
    v2={k:np.zeros_like(a) for k,a in model.k.items()}
    best=np.inf
    epoch_at=0
    i=0
    history=[]
    rng=np.random.default_rng(seed+357497)
    for epoch in range(EPOCHS):
        for idx in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/192))):
            i+=1
            correction,cache=model.forward(x[idx],True)
            prob=expit(p[idx]+correction)
            d=(w[idx]*(prob-r[idx])+.0016*correction)/(len(idx)*NA)
            grad=model.backward(cache,d)
            for key,a in model.k.items():
                g=grad[key]+.00010*a
                v1[key]=.9*v1[key]+.1*g
                v2[key]=.999*v2[key]+.001*g*g
                a-=.0023/(1+.036*epoch)*(v1[key]/(1-.9**i))/(np.sqrt(v2[key]/(1-.999**i))+1e-8)
        scores=pv+model.forward(xv)
        chosen=scores.argmin(axis=-1)
        error=rv[np.arange(len(chosen)),chosen].mean()
        history.append(float(error))
        if error<best-2e-7:
            best=float(error)
            epoch_at=epoch
            selected={k:v.copy() for k,v in model.k.items()}
        if epoch-epoch_at>=PATIENCE:
            break
    np.savez_compressed(DATA/f"{mode}_{seed}.npz",**selected)
    print(mode,seed,"epoch",epoch_at,"validation BER",round(best,6),flush=True)
    return dict(mode=mode,seed=seed,parameters=sum(a.size for a in selected.values()),
                val_ber=best,best_epoch=epoch_at,history=history)


def main():
    d,e=read("train"),read("valid")
    mean=d["features"].mean(axis=0)
    sd=d["features"].std(axis=0)
    np.savez_compressed(DATA/"normalization.npz",mean=mean,sd=sd)
    train=(features(d,mean,sd),log_odds(d["estimated"]),d["end_to_end"])
    valid=(features(e,mean,sd),log_odds(e["estimated"]),e["end_to_end"])
    models=[fit(m,s,train,valid) for m in MODES for s in SEEDS]
    (DATA/"training.json").write_text(json.dumps(models,indent=2)+"\n")


if __name__=="__main__":
    main()
