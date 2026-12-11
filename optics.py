"""Blue–green link, Beer attenuation and exact gate-integrated arrival laws."""
from pathlib import Path

import numpy as np
from scipy.special import gammainc, ndtr

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

WAVELENGTH = np.array([455.,490.,525.])
PDE = np.array([.29,.32,.36])
PURE = np.array([.009,.016,.043])
GROUP = np.array([1.371,1.361,1.355])
C = .299792458  # m/ns
V = C/GROUP
ENERGY = 70e-15  # joule per useful or pilot pulse
H = 6.62607015e-34
RADIUS = .010
DIVERGENCE = .009
PERIOD = 24.
PIXELS = 24
MEMORY = 3
MAX_LAG = 12
PILOT_EDGES = np.array([-3.,-2.,-1.1,-.3,.45,1.25,2.4,4.5,7.,10.,14.])
PILOT_ON = 28
PILOT_OFF = 20
STARTS = np.array([-2.,-1.1,-.2,.7,1.6])
WIDTHS = np.array([1.15,2.5,4.8,8.4])
GATES = np.array([(a,a+w) for a in STARTS for w in WIDTHS]+[(-2.,10.)])
NWL = len(WAVELENGTH)
NA = NWL*len(GATES)
BIT_WORDS = np.array([[float((i>>k)&1) for k in range(MEMORY)] for i in range(2**MEMORY)])


def log_uniform(rng,lo,hi,size):
    return np.exp(rng.uniform(np.log(lo),np.log(hi),size))


def calibration_delay(length):
    return length[:,None]*(GROUP-GROUP[1])/C


def channel_components(scene):
    """Parameters for the prompt term and two independently absorbed gamma paths."""
    distance=scene["length"][:,None]
    a=PURE+scene["cdom"][:,None]*np.exp(-.017*(WAVELENGTH-490.))
    a=a+scene["pigment"][:,None]*np.exp(-((WAVELENGTH-458.)/33.)**2)
    b=scene["suspension"][:,None]*(WAVELENGTH/490.)**(-scene["slope"][:,None])
    geometry=np.minimum(1.,2*(RADIUS/(DIVERGENCE*distance))**2*
                        np.exp(-2*scene["pointing"][:,None]**2))
    incident=ENERGY*(WAVELENGTH*1e-9)/(H*C*1e9)*PDE*geometry
    unscattered=np.exp(-b*distance)
    base=incident*np.exp(-a*distance)
    p=base*unscattered
    available=base*(1-unscattered)*scene["collection"][:,None]/(1+.10*b*distance)
    scale=np.clip((.65+2.2*(b*distance)**.84)*scene["stretch"][:,None]*(WAVELENGTH/490.)**(-.80),
                  .55,10.2)
    next_scale=np.clip(1.62*scale,1.2,14.)
    shift=calibration_delay(scene["length"])+scene["clock"][:,None]+scene["colour_clock"]
    relative_delay=scene["extra_delay"][:,None]
    def attenuate(mass,theta,lag,shape):
        shrink=1/(1+a*V*theta)
        return mass*np.exp(-a*V*lag)*shrink**shape, theta*shrink
    phi=scene["slow_fraction"][:,None]
    t1,theta1=attenuate(available*(1-phi),scale,.34,2.)
    t2,theta2=attenuate(available*phi,next_scale,relative_delay,2.6)
    return dict(prompt=p,tail=t1,slow=t2,centre=shift,theta=theta1,theta_slow=theta2,
                sigma=scene["sigma"],slow_delay=relative_delay,
                background=scene["background"],a=a,b=b,aperture=incident)


def _last(v,nd):
    return v[(...,)+(None,)*nd]


def integrate(comp,left,right):
    """Expected signal count in arbitrary relative-time intervals in ns."""
    left,right=np.asarray(left),np.asarray(right)
    n=left.ndim
    centre=_last(comp["centre"],n)
    sig=_last(comp["sigma"],n)
    prompt=ndtr((right-centre)/sig)-ndtr((left-centre)/sig)
    def tail(scale,delay,shape):
        low=np.maximum(left-centre-delay,0.)/scale
        high=np.maximum(right-centre-delay,0.)/scale
        # Differences of gamma CDF values give captured arrival mass.
        return gammainc(shape,high)-gammainc(shape,low)
    return (_last(comp["prompt"],n)*prompt+
            _last(comp["tail"],n)*tail(_last(comp["theta"],n),.34,2.)+
            _last(comp["slow"],n)*tail(_last(comp["theta_slow"],n),_last(comp["slow_delay"],n),2.6))


def masses(comp,gates=GATES):
    offsets=PERIOD*np.arange(MAX_LAG+1)
    signal=integrate(comp,gates[:,0,None]+offsets,gates[:,1,None]+offsets)
    background=comp["background"][:,:,None]*(gates[:,1]-gates[:,0])[None,None,:]
    remote=signal[...,MEMORY+1:].sum(axis=-1)
    return signal[...,:MEMORY+1],background+.5*remote,remote


def occupancy(mu):
    return -np.expm1(-np.maximum(mu,0.)/PIXELS)


def first_arrival_bins(masses):
    prev=np.concatenate([np.zeros_like(masses[...,:1]),np.cumsum(masses[...,:-1],axis=-1)],axis=-1)
    bins=np.exp(-prev/PIXELS)*occupancy(masses)
    return np.concatenate([bins,np.exp(-masses.sum(axis=-1,keepdims=True)/PIXELS)],axis=-1)


def pilots(scene,seed,on=PILOT_ON,off=PILOT_OFF):
    rng=np.random.default_rng(seed)
    sig=integrate(scene,PILOT_EDGES[:-1],PILOT_EDGES[1:])
    dark=scene["background"][...,None]*np.diff(PILOT_EDGES)
    prob=first_arrival_bins(sig+dark)
    observed=rng.multinomial(on*PIXELS,prob)
    dark_count=rng.binomial(off*PIXELS,occupancy(dark.sum(axis=-1)))
    return observed.astype("int16"),dark_count.astype("int16")
