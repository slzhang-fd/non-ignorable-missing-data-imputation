# Analytic complete-data scores and Hessian for the two models used in chain_check.py, compared with the
# automatic differentiation of the fitting code.
#     export REPRO=/path/to/reproducibility_materials
#     python code/real_data/chain_diagnostics/verify_scores.py IS      # or IT
import numpy as np
import torch
from scipy.special import expit
import chain_check as fit
class Deriv:
    def __init__(self,m):
        n,d=m.n_responses,m.n_eta
        assert m.n_xi==1 and m.n_cont==m.n_ord==10 and m.n_fixed_effects1==10 and m.n_bin==0
        self.d=d
        self.n=n
        self.sig=m.log_sigma.numpy()
        self.prec=np.exp(-2*self.sig)
        self.alpha=m.W_alpha.numpy()[:10,0]
        self.beta=m.W_beta.numpy()
        self.B=m.B.numpy()
        self.D=fit.lib.trans_B_to_D(m.B).numpy()
        self.delta=np.exp(self.B)
        self.delta[:,0]=1.
        self.gamma=m.W_gamma.numpy()[:,0]
        self.zeta=m.W_zeta.numpy()[:,0]
        self.X=m.x_covs1.numpy()
        self.Z=m.z_variables.numpy()
        self.k=m.W_kappa.numpy()
        self.eta_mean=self.X@m.W_coeff_eta.numpy().T
        self.xi_mean=self.X@m.W_coeff_xi.numpy().T
        self.valid=m.w_beta_mask.numpy()
        self.ids=[]
        cur=20
        for j in range(20):
            dj=int(self.valid[j].sum())
            self.ids.append(list(range(cur,cur+dj)))
            cur+=dj
        self.tb=cur
        self.tg=cur+40
        self.tk=cur+80
        self.te=self.tk+d
        self.tx=self.te+d*10
        self.p=self.tx+10
        assert self.p==fit.ds.nu_full(d,1)
        self.tpl=np.zeros((self.p,self.p))
        for i in range(d):
            r=slice(self.te+10*i,self.te+10*i+10)
            self.tpl[r,r]=-self.X.T@self.X
        # Rows of the Jacobian of ordered cutpoints with respect to
        # B_0 and the three log-spacings. Boundary cutpoints are fixed.
        self.R=np.zeros((10,6,4))
        self.R[:,1:5,:]=np.tril(np.ones((4,4)))[None,:,:]*self.delta[:,None,:]
        self.widx=np.arange(10)[None,:]
    def calc(self,m,need_h=True):
        n,d=self.n,self.d
        Y=m.responses.numpy()
        e=m.eta.numpy()
        x=m.xi.numpy()
        X=self.X
        Sc=np.empty((n,self.p))
        # Gaussian outcomes
        resid=Y[:,:10]-self.alpha-e@self.beta[:10].T
        gc=resid*self.prec
        Sc[:,:10]=gc*resid-1
        Sc[:,10:20]=gc
        # Ordinal outcomes
        y=Y[:,10:].astype(int)
        T=e@self.beta[10:].T
        lo=expit(T-self.D[self.widx,y])
        hi=expit(T-self.D[self.widx,y+1])
        gt=1-lo-hi
        Sc[:,20:self.tb]=(np.concatenate((gc,gt),1)[:,:,None]*e[:,None,:])[:,self.valid]
        # log probability = log sigmoid(T-L) + log sigmoid(U-T)
        #                  + log(1-exp(-(U-L))) for internal categories.
        gb=np.empty((n,10,4))
        gb[:,:,0]=-gt
        for j in range(1,4):
            delta=self.delta[:,j]
            gb[:,:,j]=delta*((lo-1)*(y>j)+hi*(y>=j)+(y==j)/np.expm1(delta))
        Sc[:,self.tb:self.tg]=gb.reshape(n,-1)
        # Nonresponse and the two latent regressions
        prob=expit(self.gamma+x*self.zeta)
        gz=self.Z-prob
        Sc[:,self.tg:self.tg+20]=gz
        Sc[:,self.tg+20:self.tk]=gz*x
        err=x-e@self.k.T-self.xi_mean
        Sc[:,self.tk:self.te]=err*e
        Sc[:,self.te:self.tx]=((e-self.eta_mean)[:,:,None]*X[:,None,:]).reshape(n,-1)
        Sc[:,self.tx:]=err*X
        if not need_h: return Sc,None
        H=self.tpl.copy()
        # Each continuous item contributes one small Hessian block.
        des=np.column_stack([np.ones(n),e])
        xx=des.T@des
        cross=-2*gc.T@des
        ss=-2*(gc*resid).sum(0)
        for j in range(10):
            ids=[10+j]+self.ids[j]
            H[j,j]=ss[j]
            H[j,ids]=H[ids,j]=cross[j,:len(ids)]
            H[np.ix_(ids,ids)]=-self.prec[j]*xx[:len(ids),:len(ids)]
        ql=lo*(1-lo)
        qu=hi*(1-hi)
        # Keep just the sums of the t derivatives by item and category.
        bc=np.zeros((10,6))
        be=np.zeros((10,6,d))
        counts=np.zeros((10,5))
        for cat in range(5):
            sel=(y==cat)
            counts[:,cat]=sel.sum(0)
            wlo=ql*sel
            whi=qu*sel
            bc[:,cat]+=wlo.sum(0)
            bc[:,cat+1]+=whi.sum(0)
            be[:,cat,:]+=wlo.T@e
            be[:,cat+1,:]+=whi.T@e
        hbb=-(self.R.transpose(0,2,1)@(bc[:,:,None]*self.R))
        g=1/np.expm1(self.delta[:,1:])
        ix=np.arange(1,4)
        hbb[:,ix,ix]+=gb[:,:,1:].sum(0)-counts[:,1:4]*(g*(1+g))*self.delta[:,1:]**2
        het=be.transpose(0,2,1)@self.R
        for j in range(10):
            r=slice(self.ids[j+10][0],self.ids[j+10][-1]+1)
            s=slice(self.tb+j*4,self.tb+(j+1)*4)
            H[r,r]=-e.T@((ql[:,j]+qu[:,j])[:,None]*e)
            H[r,s]=het[j]
            H[s,r]=het[j].T
            H[s,s]=hbb[j]
        qz=-prob*(1-prob)
        ia=np.arange(self.tg,self.tg+20)
        H[ia,ia]=qz.sum(0)
        H[ia+20,ia+20]=(qz*x*x).sum(0)
        H[ia+20,ia]=H[ia,ia+20]=(qz*x).sum(0)
        ids=list(range(self.tk,self.te))+list(range(self.tx,self.p))
        de=np.column_stack([e,X])
        H[np.ix_(ids,ids)]=-de.T@de
        return Sc,H
    def verify(self,m):
        Sc,H=self.calc(m)
        # Float64 autograd cross-check on the actual fitted state.
        a=m.calcu_jacobian_per_sample().numpy()
        b=m.calcu_jacobian().numpy()
        c=m.calcu_hessian().numpy()
        for name,test,ref in [('individual',Sc,a),('total',Sc.sum(0),b),('Hessian',H,c)]:
            print(name,'max abs diff',np.abs(test-ref).max(),flush=True)
            np.testing.assert_allclose(test,ref,atol=1e-7,rtol=1e-8)
if __name__=='__main__':
    import sys,time
    m,r,w,seed=fit.init(sys.argv[1],1)
    der=Deriv(m)
    with torch.no_grad():
        for i in range(100):
            m.sample_eta()
            m.sample_xi()
            m.impute()
    cur=fit.stats(m,w)[-1]
    reference=m.calcu_jacobian()[der.tk]/np.sqrt(m.n_responses)
    print('Kappa score',cur,'original',reference.item(),flush=True)
    np.testing.assert_allclose(cur,reference.item(),rtol=1e-10)
    der.verify(m)
    print('Verified',sys.argv[1],flush=True)
