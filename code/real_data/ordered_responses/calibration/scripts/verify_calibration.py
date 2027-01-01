"""Independent check of the calibrated respondent CDF on small synthetic cases.
The production formula conditions on xi. Here we condition on Y and explicitly
integrate the response probability over xi | Y, using adaptive quadrature.
"""
import math
from itertools import product
import numpy as np
from scipy.integrate import quad
from scipy.special import expit, ndtr
from calibrate import mixture, solve, fit_cutoffs, apply_cutoffs


def normal_density(v):
    return math.exp(-.5*v*v)/math.sqrt(2.*math.pi)


def adaptive_cdf(par,x,weights,cut):
    a=par["W_alpha"][0,0]
    b=par["W_beta"][0]
    k=par["W_kappa"][0]
    g=par["W_gamma"][0,0]
    h=par["W_zeta"][0,0]
    out=0.
    for i,wi in enumerate(weights):
        # Construct both variables as linear functions of independent N(0,1)s.
        # Columns are eta innovations, outcome error and response-factor error.
        v=np.r_[b,np.exp(par["log_sigma"][0]),0.]
        s=np.r_[k,0.,1.]
        y0=a+b@(par["W_coeff_eta"]@x[i])
        xi0=(par["W_coeff_xi"][0]+k@par["W_coeff_eta"])@x[i]
        sy=np.linalg.norm(v)
        d=(s@v)/sy
        sx=np.linalg.norm(s-(d/sy)*v)
        def f(z):
            def integrand(t):
                return normal_density(t)*expit(-g-h*(xi0+d*z+sx*t))
            q=quad(integrand,-10.,10.,epsabs=1e-12,epsrel=1e-12)[0]
            return q*normal_density(z)
        lim=np.clip((cut-y0)/sy,-10.,10.)
        num=quad(f,-10.,lim,epsabs=1e-11,epsrel=1e-11)[0]
        den=quad(f,-10.,10.,epsabs=1e-11,epsrel=1e-11)[0]
        out+=wi*num/den
    return out/weights.sum()


if __name__=="__main__":
    x=np.array([[.5,.3],[-.8,.4],[1.2,.8]])
    w=np.array([.5,2.,1.])
    params=dict(W_alpha=np.array([[.45]]),W_beta=np.array([[.135,-.044]]),
          W_coeff_eta=np.array([[.3,.2],[-.15,.1]]),log_sigma=np.array([np.log(.085)]),
          W_coeff_xi=np.array([[.7,-.45]]),W_gamma=np.array([[-.4]]))
    targets=[.12,.5,.83]
    diff=[]
    for h,dep in product([-1.4,1.1],[0.,.8]):
        params.update(W_kappa=np.array([[dep,-.5*dep]]),W_zeta=np.array([[h]]))
        m=mixture(params,x,w,0,192)
        cut=solve(m,targets)
        ref=np.array([adaptive_cdf(params,x,w,t) for t in cut])
        diff.extend(abs(np.asarray(targets)-ref))
        if not dep:
            mu=params["W_alpha"][0,0]+x@params["W_coeff_eta"].T@params["W_beta"][0]
            sigma=np.sqrt(np.exp(2*params["log_sigma"][0])+np.sum(params["W_beta"][0]**2))
            np.testing.assert_allclose(np.average(ndtr((cut[:,None]-mu)/sigma),axis=1,weights=w),
                                       targets,rtol=0,atol=1e-10)
    assert max(diff)<1e-8
    print("Independent integration over Y and response propensity. Maximum absolute CDF error",max(diff))

    train=np.array([[.1],[.3],[.6],[.8],[np.nan],[.4]])
    xx=np.vstack((x,x))
    ww=np.r_[w,w]
    valid=np.array([True]*5+[False])[:,None]
    col={"G18":0}
    cut=fit_cutoffs(train,xx,ww,valid,params,col)
    b=cut["G18"]["cuts"]
    assert cut["G18"]["n_train"]==4
    assert np.isneginf(b[0]) and b[1]==b[2] and b[3]==b[4]==b[5] and b[6]==b[7]
    draws=np.repeat(train[None],5,axis=0)
    draws[:,4,0]=[-1.,b[1],b[3],b[6],3.]
    decoded=apply_cutoffs(draws,np.isnan(train),cut,col)
    np.testing.assert_array_equal(decoded[:,4,0],[.1,.1,.3,.6,.8])
    np.testing.assert_array_equal(decoded[:,[0,1,2,3,5],:],draws[:,[0,1,2,3,5],:])
    # Modifying an excluded record leaves all cutpoints unchanged.
    train[-1,0]=.7
    xx[-1,:]+=50.
    ww[-1]=1.e4
    np.testing.assert_array_equal(fit_cutoffs(train,xx,ww,valid,params,col)["G18"]["cuts"],b)
    print("Verified weighted conditioning, sparse categories, ties and unchanged observed cells.")

