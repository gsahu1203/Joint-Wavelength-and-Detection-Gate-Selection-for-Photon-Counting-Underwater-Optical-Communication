"""Independent pilot-budget diagnostic and controlled spectral/background sweep."""
import json

import numpy as np
import pandas as pd

from calibrate import run
from evaluate import choose,outcomes,normalizer,NG
from generate import generate
from optics import DATA, NA, GATES, WAVELENGTH, channel_components, masses
from risk import pmf,risk_from_pmf

TEST_NAMES=("ordinary","cdom","sediment","ambient")
N=384
BUDGETS=((7,5),(28,20),(84,60))


def pilot_budget():
    cfg=json.loads((DATA/"selection.json").read_text())
    norm=normalizer()
    rows=[]
    series={}
    for j,name in enumerate(TEST_NAMES):
        seed=310555+j*278
        rng=np.random.default_rng(seed+4)
        boot=rng.integers(0,N,(2500,N))
        for on,off in BUDGETS:
            observations=generate(name,N,seed,on,off)
            d=run(observations,ablation=False)
            a=choose(d,cfg,norm,ablation=False)
            r=outcomes(d,a)
            for method in ("sequential","physics","hybrid","dense","same_rule_oracle"):
                v=r[method].mean(axis=0)
                value=v.mean()
                l,h=np.quantile(v[boot].mean(axis=1),[.025,.975])
                rows.append(dict(regime=name,method=method,on=on,off=off,scenes=N,
                                 ber=value,lo=l,hi=h,selection_regret=(v-d["end_to_end"].min(axis=1)).mean()))
                series[f"{name}_{on}_{method}"]=v
    pd.DataFrame(rows).to_csv(DATA/"pilot_budget.csv",index=False)
    np.savez_compressed(DATA/"pilot_budget_cases.npz",**series)


def controlled_map():
    cdom=np.geomspace(.0028,.17,60)
    brightness=np.geomspace(.045,13.,57)
    a,b=np.meshgrid(cdom,brightness)
    cd,rad=a.ravel(),b.ravel()
    n=len(cd)
    constant=lambda x: np.full(n,x)
    d=dict(length=constant(25.5),cdom=cd,pigment=constant(.012),suspension=constant(.042),
           slope=constant(1.12),pointing=constant(.22),collection=constant(.49),
           stretch=constant(1.04),clock=constant(.68),colour_clock=np.zeros((n,3)),
           sigma=np.full((n,3),.36),slow_fraction=constant(0.),extra_delay=constant(3.5),
           background=.012+rad[:,None]*np.array([.68,1.,1.46]))
    comp=channel_components(d)
    signal,noise,_=masses(comp)
    risk=np.concatenate([risk_from_pmf(pmf(signal[i:i+144],noise[i:i+144]))
                        for i in range(0,n,144)],axis=0)
    idx=np.arange(n)
    joint=risk.reshape(n,NA).argmin(axis=-1)
    energy=(comp["prompt"]+comp["tail"]).argmax(axis=1)
    jw,jg=np.divmod(joint,NG)
    serial=risk[idx,energy].argmin(axis=-1)
    delta=risk[idx,energy,serial]-risk[idx,jw,jg]
    step=(GATES[jg,1]-GATES[jg,0])
    assert delta.min()>-1e-12
    pd.DataFrame(dict(cdom=cd,background490=rad,optimal_nm=WAVELENGTH[jw],gate_width=step,
        optimal_gate=jg,energy_first_nm=WAVELENGTH[energy],joint_ber=risk[idx,jw,jg],
        sequential_ber=risk[idx,energy,serial],benefit=delta)).to_csv(DATA/"controlled_map.csv",index=False)


if __name__=="__main__":
    controlled_map()
    pilot_budget()
