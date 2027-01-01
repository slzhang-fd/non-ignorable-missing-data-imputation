"""ESS-specific batched equivalents of the two per-row Gaussian Gibbs updates.
The original PyTorch kernels remain available as run-time numerical checks.
No model, Pólya-Gamma generator or random number stream is replaced.
"""
import torch
import depend_funcs_ig_poly as lib

eta_original=lib.sample_eta_nonig_poly_reg_jit
xi_original=lib.sample_xi_combined_reg_jit
N_CHECK={1,25,1500,6000,6001,9000,9001,15000,24000,24199}
info={name:dict(calls=0,checks=0,max_abs_diff=0.,nonfinite_before_original_cleanup=0)
      for name in ('eta','xi')}


def draw(prec,m,z):
    # Covariance Cholesky orientation is the same as in the scalar implementation.
    if z.shape[1]==1:
        s=prec.reshape(-1,1).reciprocal()
        return s*m+s.sqrt()*z
    chol=torch.linalg.cholesky(prec)
    cov=torch.cholesky_inverse(chol)
    L=torch.linalg.cholesky(cov)
    return (torch.bmm(cov,m[...,None])+torch.bmm(L,z[...,None])).squeeze(-1)


def check(name,v,ref,args):
    stats=info[name]
    stats['calls']+=1
    stats['nonfinite_before_original_cleanup']+=int((~torch.isfinite(v)).sum())
    # Keep the same nonfinite handling as the supplied R2 functions.
    v=v.nan_to_num(posinf=0.,neginf=0.)
    if stats['calls'] in N_CHECK:
        truth=ref(*args)
        torch.testing.assert_close(v,truth,rtol=1e-9,atol=2e-10)
        stats['checks']+=1
        stats['max_abs_diff']=max(stats['max_abs_diff'], (v-truth).abs().max().item())
    return v


def eta(*args):
    yc,yb,zo,bc,bb,bo,ac,ab,ao,prec,k,xi,fx,om,oo,z=args
    assert yb.shape[1]==0 and not bb.numel()
    p=k.shape[1]
    base=bc.T@(prec[:,None]*bc)+torch.eye(p)+k.T@k
    A=base+(oo@((bo[:,:,None]*bo[:,None,:]).flatten(1))).reshape(-1,p,p)
    m=((yc-ac)*prec)@bc + (oo*(zo-ao))@bo + xi@k + fx
    return check("eta",draw(A,m,z),eta_original,args)


def xi(*args):
    zv,w,g,ek,fx,om,z=args
    assert w.shape[1]==1
    a=1+om@(w*w)
    m=ek+(zv-.5)@w-(om*g)@w+fx
    return check("xi",draw(a,m,z),xi_original,args)


def install():
    lib.sample_eta_nonig_poly_reg_jit=eta
    lib.sample_xi_combined_reg_jit=xi
