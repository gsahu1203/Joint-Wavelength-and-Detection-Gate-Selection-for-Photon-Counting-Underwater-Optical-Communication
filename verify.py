"""Cross-check the count model, optimisation, circuit and delayed history."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import xlogy,xlog1py

from calibrate import RIDGE,weighted_two_terms
from evaluate import NG
from generate import SPLITS
from learn import Model,MODES,qfeatures
from optics import (DATA,GATES,PIXELS,PERIOD,MAX_LAG,WIDTHS,STARTS,channel_components,integrate,
                    first_arrival_bins,occupancy)
from risk import LOG_CHOOSE,X,pmf,risk_from_pmf


def statevector(a,t):
    bits=((np.arange(8)[:,None]>>np.array([2,1,0])[None,:])&1)
    z=1-2*bits
    rotation=np.prod(np.where(bits,np.sin(a/2),np.cos(a/2)),axis=1)
    phase=t[0]*z[:,0]*z[:,1]+t[1]*z[:,1]*z[:,2]+t[2]*z[:,2]*z[:,0]
    state=rotation*np.exp(-.5j*phase)
    flip=np.arange(8)[:,None]^np.array([4,2,1])[None,:]
    sx=np.sum(state.conj()[:,None]*state[flip],axis=0).real
    sy=np.sum(state.conj()[:,None]*(-1j*z)*state[flip],axis=0).real
    return np.r_[sx,sy,np.dot(abs(state)**2,z.prod(axis=1))]


def memory_check():
    with np.load(DATA/"scenes_two_path.npz") as f:
        scene=dict(f)
    comp=channel_components(scene)
    with np.load(DATA/"choices_two_path.npz") as f:
        pair=f["physics"][0]
    wave,g=np.divmod(pair,NG)
    lags=PERIOD*np.arange(MAX_LAG+1)
    amount=integrate(comp,GATES[:,0,None]+lags,GATES[:,1,None]+lags)
    row=np.arange(len(g))
    signals=amount[row,wave,g]
    durations=GATES[g,1]-GATES[g,0]
    background=scene["background"][row,wave]*durations
    with np.load(DATA/"fitted_two_path.npz") as f:
        selection=f["rules"][row,pair]
    first=pmf(signals[:,:4],background+.5*signals[:,4:].sum(axis=1))
    approximate=risk_from_pmf(first,selection)
    words=((np.arange(64)[:,None]>>np.arange(6)[None,:])&1)
    base=signals[:,1:7]@words.T+(background+.5*signals[:,7:].sum(axis=1))[:,None]
    def distribution(t):
        p=occupancy(t)[...,None]
        return np.exp(LOG_CHOOSE+xlogy(X,p)+xlog1py(PIXELS-X,-p)).mean(axis=-2)
    six=np.stack([distribution(base),distribution(base+signals[:,:1])],axis=-2)
    exact=risk_from_pmf(six,selection)
    return dict(mean_abs_ber_difference=float(np.mean(abs(approximate-exact))),
                max_abs_ber_difference=float(np.max(abs(approximate-exact))),
                largest_remote_photons=float(np.max(signals[:,4:].sum(axis=1)),
                ))


def main():
    r=np.random.default_rng(350449)
    max_nnls=0.
    for _ in range(240):
        p,t,v,w=r.random(10),r.random(10),r.normal(.2,1.2,10),r.random(10)
        a,b,energy=weighted_two_terms(p,t,v,w)
        A=np.vstack([np.sqrt(w)[:,None]*np.column_stack([p,t]),np.eye(2)*np.sqrt(RIDGE)])
        z=np.r_[np.sqrt(w)*v,0.,0.]
        ab,_=nnls(A,z)
        max_nnls=max(max_nnls,np.max(abs(np.array([a,b])-ab)))
    max_circuit=max(np.max(abs(qfeatures(a[None],t)[0]-statevector(a,t)))
                    for a,t in zip(r.uniform(-np.pi,np.pi,(100,3)),r.uniform(-np.pi,np.pi,(100,3))))
    assert max_nnls<1e-10 and max_circuit<3e-15
    grad={}
    for name in MODES:
        model=Model(17,name,761)
        x=r.normal(size=(7,17))
        weights=r.normal(size=(7,len(GATES)*3))
        _,cache=model.forward(x,True)
        g=model.backward(cache,weights)
        largest=0.
        for key,v in model.k.items():
            for k in r.choice(v.size,min(v.size,2),replace=False):
                keep=v.flat[k]
                h=1e-5
                v.flat[k]=keep+h
                up=np.sum(model.forward(x)*weights)
                v.flat[k]=keep-h
                down=np.sum(model.forward(x)*weights)
                v.flat[k]=keep
                largest=max(largest,abs(g[key].flat[k]-(up-down)/(2*h)))
        grad[name]=largest
    assert max(grad.values())<2e-7
    ids=[]
    for name,(n,_) in SPLITS.items():
        with np.load(DATA/f"scenes_{name}.npz") as f:
            assert len(f["id"])==n
            ids.extend(f["id"])
            assert (f["pilot"].sum(axis=-1)==PIXELS*f["on"]).all()
            assert (f["dark"]<=PIXELS*f["off"]).all()
            assert (f["truth"]>=-1e-12).all()
            current=f["truth"][...,:-1,0].reshape(n,3,len(STARTS),len(WIDTHS))
            assert np.diff(current,axis=-1).min()>=-1e-12
            comp=channel_components(dict(f))
            total=comp["prompt"]+comp["tail"]+comp["slow"]
            assert np.all(total<=comp["aperture"]*np.exp(-comp["a"]*f["length"][:,None])+1e-11)
    assert len(ids)==len(set(ids))
    masses=r.uniform(0,240,(95,10))
    pilot=first_arrival_bins(masses)
    assert np.max(abs(pilot.sum(axis=-1)-1))<3e-15 and pilot.min()>=0
    p=pmf(r.uniform(0,26,(120,4)),r.uniform(0,32,120))
    drift=float(np.max(abs(p.sum(axis=-1)-1)))
    assert drift<2e-14
    agreement=pd.read_csv(DATA/"occupancy_crosscheck.csv")
    result=dict(unique_primary_scenes=len(ids),cases_NNLS=240,
        nnls_max_coefficient_difference=float(max_nnls),statevector_max_difference=float(max_circuit),
        gradient_check_abs_max=grad,pmf_max_normalization_error=drift,
        bit_audit_count=int(agreement.synthetic_bits.sum()),bit_audit_max_z=float(abs(agreement.z).max()),
        bit_audit_max_abs_ber_difference=float(abs(agreement.analytic-agreement.sampled).max()),
        six_history_check=memory_check())
    (DATA/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
