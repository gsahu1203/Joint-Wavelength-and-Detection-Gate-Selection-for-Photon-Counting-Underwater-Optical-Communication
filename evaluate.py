"""Paired action selection, Monte Carlo agreement audit, and regime-level reports."""
import json

import numpy as np
import pandas as pd

from generate import TESTS
from learn import MODES,SEEDS,Model,features,log_odds,read
from optics import DATA,GATES,NWL,PIXELS,WAVELENGTH,occupancy
from risk import pmf,risk_from_pmf

NG=len(GATES)
METHODS=("fixed","wavelength","blue","green","wide","sequential","raw","independent","memoryless",
         "physics",*MODES,"same_rule_oracle","bayes_oracle")
CONTRASTS=(("physics","fixed"),("physics","wavelength"),("physics","sequential"),("physics","wide"),
           ("physics","raw"),("physics","independent"),("physics","memoryless"),
           ("hybrid","physics"),("dense","physics"),("hybrid","dense"),
           ("hybrid","fourier"),("hybrid","separable"))


def validation_config():
    d=read("valid")
    pred=d["estimated"].reshape(-1,NWL,NG)
    realized=d["end_to_end"]
    rows=np.arange(len(realized))
    with_same_gate=pred.argmin(axis=1)*NG+np.arange(NG)
    fixed=int(realized.mean(axis=0).argmin())
    gate=int(realized[rows[:,None],with_same_gate].mean(axis=0).argmin())
    return dict(fixed=fixed,gate=gate)


def normalizer():
    with np.load(DATA/"normalization.npz") as f:
        return dict(f)


def choose(d,config,norm,ablation=True):
    p=d["estimated"].reshape(-1,NWL,NG)
    n=len(p)
    ii=np.arange(n)
    g=config["gate"]
    peak=(d["prompt"]+d["tail"]).argmax(axis=1)
    q=dict(fixed=np.full(n,config["fixed"]),wavelength=p[...,g].argmin(axis=1)*NG+g,
           wide=p[...,-1].argmin(axis=1)*NG+NG-1,
           blue=p[:,0].argmin(axis=-1),green=2*NG+p[:,2].argmin(axis=-1),
           sequential=NG*peak+p[ii,peak].argmin(axis=-1),
           physics=d["estimated"].argmin(axis=1),
           same_rule_oracle=d["end_to_end"].argmin(axis=1),
           bayes_oracle=d["oracle"].argmin(axis=1))
    if ablation:
        q.update(raw=d["raw_pred"].argmin(axis=1),
                 independent=d["indep_pred"].argmin(axis=1),
                 memoryless=d["memoryless_pred"].argmin(axis=1))
    f=features(d,norm["mean"],norm["sd"])
    base=log_odds(d["estimated"])
    for m in MODES:
        q[m]=[]
        for seed in SEEDS:
            model=Model(f.shape[1],m,seed)
            model.load(DATA/f"{m}_{seed}.npz")
            q[m].append((base+model.forward(f)).argmin(axis=1))
        q[m]=np.array(q[m])
    return {k:np.atleast_2d(v) for k,v in q.items()}


def outcomes(d,actions):
    metrics=dict(raw="raw_deploy",independent="indep_deploy",memoryless="memoryless_deploy",bayes_oracle="oracle")
    return {k:d[metrics.get(k,"end_to_end")][np.arange(len(d["estimated"])),chosen]
            for k,chosen in actions.items()}


def simulate_bits(d,latent,index,seed):
    """Check finite payload evaluation from Poisson counts under the exact model."""
    n=len(index)
    ii=np.arange(n)
    wl,gate=np.divmod(index,NG)
    amp=latent["truth"][ii,wl,gate]
    bg=latent["noise"][ii,wl,gate]
    rule=d["rules"][ii,index]
    rng=np.random.default_rng(seed)
    blocks=4096
    sent=rng.integers(0,2,size=(n,blocks,amp.shape[-1]))
    mu=(sent*amp[:,None,:]).sum(axis=-1)+bg[:,None]
    fired=rng.binomial(PIXELS,occupancy(mu))
    errors=(rule[ii[:,None],fired]!=sent[...,0])
    truth=d["end_to_end"][ii,index]
    standard_error=np.sqrt(np.sum(truth*(1-truth))/(n*n*blocks))
    return (int(n*blocks),float(truth.mean()),float(errors.mean()),float(standard_error))


def main():
    cfg=validation_config()
    (DATA/"selection.json").write_text(json.dumps(cfg,indent=2)+"\n")
    norm=normalizer()
    summary,paired,selections,checks=[],[],[],[]
    for j,name in enumerate(TESTS):
        d=read(name)
        n=len(d["estimated"])
        a=choose(d,cfg,norm)
        y=outcomes(d,a)
        target=d["end_to_end"].min(axis=-1)
        average={}
        for method in METHODS:
            average[method]=y[method].mean(axis=0)
            for i,x in enumerate(a[method]):
                row=y[method][i]
                wl,g=np.divmod(x,NG)
                summary.append(dict(regime=name,method=method,seed=SEEDS[i] if method in MODES else -1,
                     scenes=n,ber=row.mean(),regret=float(np.mean(row-target)) if method!="bayes_oracle" else np.nan,
                     gate_width=(GATES[g,1]-GATES[g,0]).mean(),
                     same_pair=(x==a["same_rule_oracle"][0]).mean(),
                     aperture_failure=(row>.1).mean()))
                for b,label in enumerate(WAVELENGTH):
                    selections.append(dict(regime=name,method=method,seed=SEEDS[i] if method in MODES else -1,
                                           wavelength=int(label),fraction=(wl==b).mean()))
        boot=np.random.default_rng(775003+j).integers(0,n,size=(4000,n))
        for m,base in CONTRASTS:
            delta=average[m]-average[base]
            l,h=np.quantile(delta[boot].mean(axis=1),[.025,.975])
            paired.append(dict(regime=name,method=m,baseline=base,delta=delta.mean(),lo=l,hi=h))
        with np.load(DATA/f"scenes_{name}.npz") as f:
            lat={k:f[k] for k in ("truth","noise")}
        for method,index in [("physics",a["physics"][0]),("hybrid",a["hybrid"][0])]:
            trials,analytic,simulated,se=simulate_bits(d,lat,index,592315+10*j+len(method))
            checks.append(dict(regime=name,method=method,synthetic_bits=trials,analytic=analytic,
                               sampled=simulated,standard_error=se,z=(simulated-analytic)/se))
        np.savez_compressed(DATA/f"choices_{name}.npz",
                            **a,**{"ber_"+m:r for m,r in y.items()})
        print(name,{m:round(100*x.mean(),3) for m,x in average.items()},flush=True)
    pd.DataFrame(summary).to_csv(DATA/"metrics.csv",index=False)
    pd.DataFrame(paired).to_csv(DATA/"paired.csv",index=False)
    pd.DataFrame(selections).to_csv(DATA/"wavelengths.csv",index=False)
    pd.DataFrame(checks).to_csv(DATA/"occupancy_crosscheck.csv",index=False)


if __name__=="__main__":
    main()
