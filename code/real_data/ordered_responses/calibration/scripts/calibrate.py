"""Compute ordinal boundaries using *only* the retained training responses.

For each cut k, match the empirical weighted Pr(Y <= k | answered)
to the weighted continuous model CDF among responding covariate profiles.
Only the cut points change. No held-out answer is an argument.
"""
import numpy as np
from scipy.special import expit,ndtr,roots_hermitenorm
from scipy.optimize import brentq


def mixture(params,x,w,j,nodes=30):
    """Return locations and mixing probabilities for Y* | x, item answered.
    R2 code uses z=0 for answered. K2=1 allows one-dimensional quadrature.
    """
    alpha,beta=params["W_alpha"][j,0],params["W_beta"][j]
    gamma,zeta=params["W_gamma"][j,0],params["W_zeta"][j,0]
    assert params["W_kappa"].shape[0]==1
    kap=params["W_kappa"][0]
    mu_eta=x@params["W_coeff_eta"].T
    mu_xi=x@params["W_coeff_xi"][0]+mu_eta@kap
    mu_y=alpha+mu_eta@beta
    sd_xi=np.sqrt(1.+kap@kap)
    slope=(beta@kap)/sd_xi
    sd=np.sqrt(np.exp(2*params["log_sigma"][j])+beta@beta-slope*slope)
    u,g=roots_hermitenorm(nodes)
    loc=mu_y[:,None]+slope*u[None,:]
    xi=mu_xi[:,None]+sd_xi*u[None,:]
    prob=g[None,:]*expit(-gamma-zeta*xi)
    # Training respondents already have the respondent covariate distribution.
    prob/=prob.sum(1,keepdims=True)
    prob*=w[:,None]/w.sum()
    assert abs(prob.sum()-1)<1e-11 and sd>0 and np.isfinite(loc).all()
    return loc.ravel(),prob.ravel(),sd


def solve(mix,targets):
    loc,prob,sd=mix
    a,b=loc.min()-12*sd,loc.max()+12*sd
    def cdf(x):
        return prob@ndtr((x-loc)/sd)
    cut=[]
    for q in targets:
        if q<=0: cut.append(-np.inf)
        elif q>=1: cut.append(np.inf)
        else: cut.append(brentq(lambda t:cdf(t)-q,a,b,xtol=1.e-12))
    return np.array(cut)


def fit_cutoffs(train,x,weights,valid,params,cols,tol=1.e-7):
    """valid only marks genuine questionnaire responses, excluding structural zeros.
    tol is the tolerance of the quadrature check, in cumulative share."""
    answer={}
    for item,j in cols.items():
        ok=valid[:,j] & np.isfinite(train[:,j])
        xx=x[ok]
        w=weights[ok]
        top=9 if item=="F41" else 8
        y=(train[ok,j]*10).round().astype(int)
        assert np.allclose(y,train[ok,j]*10) and y.min()>=0 and y.max()<=top
        bins=np.bincount(y,weights=w,minlength=top+1)
        targets=(bins.cumsum()[:-1]/bins.sum()).clip(0.,1.)
        targets[np.arange(top)>=y.max()]=1.
        for order in (24,48,96,176,320,576,960):
            cuts=solve(mixture(params,xx,w,j,order),targets)
            loc,prob,sd=mixture(params,xx,w,j,2*order)
            error=max(abs(prob@ndtr((t-loc)/sd)-q) for t,q in zip(cuts,targets))
            if error<1.e-7: break
        assert error<tol and (cuts[:-1]<=cuts[1:]).all(),(item,error)
        answer[item]=dict(cuts=cuts,n_train=int(ok.sum()),max_cdf_error=float(error),order=int(order))
    return answer


def apply_cutoffs(pred,mask,cal,cols):
    """Apply cutoffs only to filled-in cells. Work on a copy of R2 predictions."""
    out=pred.copy()
    for item,j in cols.items():
        use=mask[:,j]
        y=pred[:,use,j]
        out[:,use,j]=np.searchsorted(cal[item]["cuts"],y,side="left")/10.
    assert (pred[:,~mask]==out[:,~mask]).all()
    return out


def export_boundaries(cal):
    return {name:dict(n_train=cfg["n_train"],order=cfg["order"],max_cdf_error=cfg["max_cdf_error"],
                    cutoffs=[float(t*10) if np.isfinite(t) else ("minus_inf" if t<0 else "plus_inf")
                             for t in cfg["cuts"]]) for name,cfg in cal.items()}
