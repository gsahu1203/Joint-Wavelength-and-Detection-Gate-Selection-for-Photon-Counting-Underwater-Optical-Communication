"""Exact occupancy PMFs, optimal decisions and deployable-risk evaluation."""
import numpy as np
from scipy.special import gammaln,xlog1py,xlogy

from optics import PIXELS,BIT_WORDS,occupancy

X=np.arange(PIXELS+1)
LOG_CHOOSE=gammaln(PIXELS+1)-gammaln(X+1)-gammaln(PIXELS-X+1)


def pmf(sig,noise,include_history=True):
    """Probability mass for each bit and gate, marginal over 3 prior OOK bits."""
    previous=sig[...,1:]@BIT_WORDS.T if include_history else np.zeros(sig.shape[:-1]+(1,))
    under=previous+noise[...,None]
    result=[]
    for b in (0,1):
        p=occupancy(under+b*sig[...,0,None])[...,None]
        mass=np.exp(LOG_CHOOSE+xlogy(X,p)+xlog1py(PIXELS-X,-p))
        result.append(mass.mean(axis=-2))
    return np.stack(result,axis=-2)


def risk_from_pmf(mass, rule=None):
    if rule is None:
        return .5*np.minimum(mass[...,0,:],mass[...,1,:]).sum(axis=-1)
    return .5*np.where(rule,mass[...,0,:],mass[...,1,:]).sum(axis=-1)


def score_pair(truth,noise,fitted,fitted_noise):
    estimate=pmf(fitted,fitted_noise)
    action=estimate[...,1,:]>estimate[...,0,:]
    actual=pmf(truth,noise)
    return (risk_from_pmf(estimate),risk_from_pmf(actual,action),
            risk_from_pmf(actual),action)
