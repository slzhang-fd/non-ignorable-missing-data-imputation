"""Sensitivity analysis using Section 3 ordinal logistic responses with item-specific thresholds.

ESS item order, response model, country dimensions and covariates are unchanged.
The joint ordinal-category/auxiliary refresh is the one described in R2 D.8.
For validation only; no routine for variance estimation is substituted.
"""
import contextlib
import math
import os

import numpy as np
import torch
from torch.nn import functional as tf
import masked_fit as mf
import depend_funcs_ig_poly as lib
from design import COLS

CONT=[1,2,3,4]
ORD=[0]+list(range(5,20))
MAX=[9]+[8]*5+[4]*10


def init_cutpoints(train):
    # Ordered logit quantiles from training data. The half count serves only
    # to initialize finite thresholds in sparse cells. The likelihood is unpenalized.
    b=torch.zeros(len(ORD),9)
    empty=[]
    for h,(j,maxj) in enumerate(zip(ORD,MAX)):
        z=train[:,j]
        y=z[torch.isfinite(z)]
        assert torch.equal(y,y.round()) and y.min()>=0 and y.max()<=maxj
        count=torch.bincount(y.long(),minlength=maxj+1)
        for k in torch.where(count==0)[0].tolist():
            empty.append((j,k))
        sm=count+.5
        d=torch.logit(sm.cumsum(0)[:-1]/sm.sum())
        b[h,0]=d[0]
        b[h,1:maxj]=d.diff().log()
    return b,empty


def make_cutpoints(b,active):
    # A padded +infinity sentinel is never an estimated parameter.
    d=torch.cat([b[:,:1],b[:,:1]+b[:,1:].exp().cumsum(1)],1)
    d=d.masked_fill(~active,torch.inf)
    left=torch.full((len(d),1),-torch.inf)
    return torch.cat([left,d,-left],1)


def bounds(d,y):
    lo=d.gather(1,y.T).T
    hi=d.gather(1,y.T+1).T
    return lo,hi


def truncated(a,b,m,pg):
    root=pg.sqrt()
    lo=(a-m)*root
    hi=(b-m)*root
    rev=lo>0
    u=torch.rand_like(m)
    # In the upper tail work with the survival probability, avoiding 1 - epsilon.
    lower=.5*torch.erfc(torch.where(rev,hi,-lo)/math.sqrt(2.))
    upper=.5*torch.erfc(torch.where(rev,lo,-hi)/math.sqrt(2.))
    p=lower+torch.where(rev,1.-u,u)*(upper-lower)
    q=torch.special.ndtri(p)
    out=m+torch.where(rev,-q,q)/root
    assert torch.isfinite(out).all() and ((out>=a-1.e-10)&(out<=b+1.e-10)).all()
    return out


class OrderedFit(mf.Fit):
    def __init__(self,train,x,cov,params,z):
        super().__init__(train.clone(),x.clone(),cov.clone(),params)
        self.z_variables=z.clone()
        self.active=torch.arange(9)[None,:]<torch.tensor(MAX)[:,None]
        self.missord=self.missing_indices[:,ORD]
        self.misscont=self.missing_indices[:,CONT]
        self.emptycol=torch.zeros(len(train),0)
        self.audited=False
        assert int(self.active.sum())==89
        assert torch.equal(self.missing_indices,train.isnan())
        assert (z.bool()<=self.missing_indices).all()

    def cuts(self):
        return make_cutpoints(self.B,self.active)

    def sample_eta(self):
        b=self.W_beta.tril()
        loc=self.eta@b[ORD].T
        omega=torch.as_tensor(lib.polya_gamma_sample(
                    h=2,z=(loc-self.z_ord).numpy(),pg=self.pg))
        lo,hi=bounds(self.cuts(),self.responses[:,ORD].long())
        self.z_ord=truncated(lo,hi,loc,omega)
        self.eta=lib.sample_eta_nonig_poly_reg_jit(
            self.responses[:,CONT],self.emptycol,self.z_ord,b[CONT],b[:0],b[ORD],
            self.x_covs@self.W_alpha[CONT].T,self.emptycol,torch.zeros_like(loc),
            1./self.log_sigma.exp().square(),self.W_kappa,
            self.xi-self.x_covs1@self.W_coeff_xi.T,self.x_covs1@self.W_coeff_eta.T,
            self.emptycol,omega,torch.randn_like(self.eta))

    def impute(self):
        temp=self.eta@self.W_beta.tril().T
        yc=temp[:,CONT]+self.W_alpha[CONT].T+torch.randn(self.n_responses,len(CONT))*self.log_sigma.exp()
        self.responses[:,CONT]=torch.where(self.misscont,yc,self.responses[:,CONT])
        # Draw the missing ordinal category jointly with its logistic latent response.
        u=torch.rand(self.n_responses,len(ORD)).clamp(min=1.e-16,max=1.-1.e-16)
        w=temp[:,ORD]+torch.logit(u)
        self.z_ord=torch.where(self.missord,w,self.z_ord)
        yo=(w[...,None]>self.cuts()[None,:,1:-1]).sum(2).double()
        self.responses[:,ORD]=torch.where(self.missord,yo,self.responses[:,ORD])

    def calcu_loglik(self):
        temp=self.eta@self.W_beta.tril().T
        resid=self.responses[:,CONT]-self.W_alpha[CONT].T-temp[:,CONT]
        val=-(.5*(resid/self.log_sigma.exp()).square()+self.log_sigma).sum()
        val-=.5*resid.numel()*math.log(2*math.pi)
        loc=temp[:,ORD]
        y=self.responses[:,ORD].long()
        cut=self.cuts()
        lo,hi=bounds(cut,y)
        # log{sigmoid(t-lower) - sigmoid(t-upper)}, robust for extreme scores.
        term=tf.logsigmoid(loc-lo)+tf.logsigmoid(hi-loc)+torch.log(-torch.expm1(lo-hi))
        val=val+term.sum()
        logits=self.x_covs@self.W_gamma.T+self.xi@self.W_zeta.tril().T
        val=val+(self.z_variables*logits-tf.softplus(logits)).sum()
        rx=self.xi-self.x_covs1@self.W_coeff_xi.T-self.eta@self.W_kappa.T
        re=self.eta-self.x_covs1@self.W_coeff_eta.T
        val=val-.5*(rx.square().sum()+re.square().sum())-.5*(rx.numel()+re.numel())*math.log(2*math.pi)
        if not self.audited:
            self.check_ordinal(loc,y,term)
        return val/self.n_responses

    def check_ordinal(self,t,y,term):
        # Independently construct each item's full vector of category probabilities.
        pieces=[]
        err=0.
        for h,m in enumerate(MAX):
            levels=[self.B[h,0]]
            for k in range(1,m):
                levels.append(levels[-1]+self.B[h,k].exp())
            cdf=torch.sigmoid(torch.stack(levels)[None,:]-t[:,h:h+1])
            pr=torch.diff(torch.cat([torch.zeros_like(cdf[:,:1]),cdf,torch.ones_like(cdf[:,:1])],1),dim=1)
            assert pr.shape==(len(t),m+1) and (pr>=0).all()
            err=max(err,float((pr.sum(1)-1).abs().max().detach()))
            pieces.append(pr.gather(1,y[:,h:h+1]).log())
        ref=torch.cat(pieces,1)
        torch.testing.assert_close(term,ref,atol=1e-7,rtol=1e-7)
        g1=torch.autograd.grad(term.sum()/len(t),[t,self.B],retain_graph=True)
        g2=torch.autograd.grad(ref.sum()/len(t),[t,self.B])
        errg=0.
        for a,b in zip(g1,g2):
            torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-8)
            errg=max(errg,float((a-b).abs().max()))
        assert (g1[1][~self.active]==0).all()
        self.audited=dict(initial_prob_sum_error=err,max_logprob_diff=float((term-ref).abs().max().detach()),
                          max_ordinal_grad_diff=errg)


def ordinal_fit(data,covariates,miss_ind,k1,k2,seed,quick=False):
    mf.batch_kernels.install()
    torch.manual_seed(seed)
    train=torch.tensor(data,dtype=torch.float64)
    changed=list(COLS.values())
    train[:,changed]=(train[:,changed]*10).round()
    cov=torch.tensor(covariates,dtype=torch.float64)
    z=torch.tensor(miss_ind,dtype=torch.float64)
    x,params=mf.initial(len(data),cov.shape[1],k1,k2)
    cut,empty=init_cutpoints(train)
    params.update(continuous_cols=CONT,ordinal_cols=ORD,binary_cols=[],
                  log_sigma=torch.zeros(4),B=cut)
    fit=OrderedFit(train,x,cov,params,z)
    for choice,iterations in (("Adam",6000),("MySA_Ruppert",3000)):
        with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
            fit.fit(optimizer_choice=choice,max_iter=12 if quick else iterations,lr=.01,fix_kappa=False)
        assert np.isfinite(fit.losses).all()
        mf.mark(choice+" finished")
    params.update({key:getattr(fit,key).detach().clone() for key in mf.PARAMS})
    assert all(params[key].isfinite().all() for key in mf.PARAMS)
    assert torch.equal(params['W_beta'],params['W_beta'].tril())
    assert (params['W_alpha'][ORD,:]==0).all()
    fresh=OrderedFit(train,x,cov,params,z)
    result=mf.copies(fresh,steps=10 if quick else 15000)
    assert result.isfinite().all() and (result[:,train.isfinite()]==train[train.isfinite()]).all()
    for h,(j,maximum) in enumerate(zip(ORD,MAX)):
        col=result[:,:,j]
        assert (col==col.round()).all() and col.min()>=0 and col.max()<=maximum
        th=fresh.cuts()[h,1:1+maximum]
        assert th.isfinite().all() and (th.diff()>0).all()
    result[:,:,changed]/=10.
    diag={**fit.audited,"empty_training_levels":empty,"thresholds":89,"ordered":16,"continuous":4,
          "kernels":mf.batch_kernels.info}
    if not quick:
        assert all(v['calls']==24200 and v['checks']==10 for v in diag["kernels"].values())
    return result.numpy(),diag
