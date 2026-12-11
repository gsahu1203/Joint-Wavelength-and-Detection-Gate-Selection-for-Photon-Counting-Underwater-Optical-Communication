"""Reproducible synthetic regimes and censored pilot measurements."""
import argparse

import numpy as np

from optics import DATA,NWL,PILOT_ON,PILOT_OFF,channel_components,log_uniform,masses,pilots

SPLITS={
    "train":(4480,971837),
    "valid":(768,395671),
    "ordinary":(576,772349),
    "cdom":(576,383909),
    "sediment":(576,921599),
    "ambient":(576,572419),
    "timing":(576,592627),
    "two_path":(576,166939),
}
TESTS=tuple(list(SPLITS)[2:])


def scene_parameters(name,n,seed):
    rng=np.random.default_rng(seed)
    length=rng.uniform(8,38,n)
    cdom=log_uniform(rng,.0035,.071,n)
    pigment=log_uniform(rng,.0015,.026,n)
    suspension=log_uniform(rng,.012,.087,n)
    slope=rng.uniform(.30,1.65,n)
    pointing=rng.uniform(.02,.53,n)
    collection=rng.uniform(.18,.69,n)
    stretch=rng.uniform(.66,1.36,n)
    sigma=rng.uniform(.24,.51,(n,NWL))
    clock=rng.uniform(-.91,1.28,n)
    colour_clock=rng.normal(0,.106,(n,NWL))
    bg_scale=log_uniform(rng,.07,1.95,n)
    spectral_tilt=rng.normal(0,.49,n)
    slow_fraction=np.zeros(n)
    extra_delay=rng.uniform(3.1,6.2,n)
    if name=="cdom":
        cdom=log_uniform(rng,.063,.148,n)
        length=rng.uniform(8,30,n)
    elif name=="sediment":
        suspension=log_uniform(rng,.077,.19,n)
        length=rng.uniform(11,42,n)
        stretch=rng.uniform(.9,1.75,n)
    elif name=="ambient":
        bg_scale=log_uniform(rng,1.9,8.2,n)
        spectral_tilt=rng.choice([-1.,1.],n)*rng.uniform(.30,1.30,n)
    elif name=="timing":
        clock=rng.uniform(1.06,2.55,n)
        colour_clock=rng.normal(0,.36,(n,NWL))
        sigma=rng.uniform(.37,.71,(n,NWL))
    elif name=="two_path":
        slow_fraction=rng.uniform(.24,.62,n)
        extra_delay=rng.uniform(2.75,8.4,n)
        suspension=log_uniform(rng,.036,.14,n)
    spectral=(np.array([-.90,0.,.90])[None,:]*spectral_tilt[:,None]
              +rng.normal(0,.12,(n,NWL)))
    background=.012+bg_scale[:,None]*np.exp(spectral)
    return dict(length=length,cdom=cdom,pigment=pigment,suspension=suspension,slope=slope,
                pointing=pointing,collection=collection,stretch=stretch,sigma=sigma,
                clock=clock,colour_clock=colour_clock,background=background,
                slow_fraction=slow_fraction,extra_delay=extra_delay)


def generate(name,n,seed,on=PILOT_ON,off=PILOT_OFF):
    scene=scene_parameters(name,n,seed)
    profile=channel_components(scene)
    counts,dark=pilots(profile,seed+20939,on,off)
    signal,bg,remote=masses(profile)
    return dict(**scene, id=seed*10000+np.arange(n),pilot=counts,dark=dark,
                on=np.array(on),off=np.array(off),truth=signal,noise=bg,remote=remote,
                absorption=profile["a"],scattering=profile["b"],
                centre=profile["centre"],aperture=profile["aperture"],
                count_prompt=profile["prompt"],count_tail=profile["tail"],count_slow=profile["slow"],
                shape_tail=profile["theta"],shape_slow=profile["theta_slow"])


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("splits",nargs="*",default=list(SPLITS))
    args=cli.parse_args()
    for name in args.splits:
        n,seed=SPLITS[name]
        d=generate(name,n,seed)
        np.savez_compressed(DATA/f"scenes_{name}.npz",**d)
        print(name,n,"median current-pulse counts",round(float(np.median(d["truth"][...,-1,0])),3),
              "maximum remote gate count",round(float(np.max(d["remote"])),5),flush=True)


if __name__=="__main__":
    main()
