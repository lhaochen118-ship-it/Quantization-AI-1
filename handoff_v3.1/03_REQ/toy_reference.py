"""CPU synthetic capacity/transfer test; not LLM evidence. numpy only."""
import numpy as np, json, itertools
from pathlib import Path

def softmax(a):
    a=a-a.max(axis=-1,keepdims=True); a=np.exp(a); return a/a.sum(axis=-1,keepdims=True)
def native(logits, outputs):
    idx=np.argsort(-logits,axis=1)[:,:2]; w=softmax(np.take_along_axis(logits,idx,axis=1)); y=(outputs[np.arange(len(idx))[:,None],idx]*w[:,:,None]).sum(1); return y,idx,w

def segment(target,a,b):
    d=a-b; t=np.clip(((target-b)*d).sum(-1)/np.maximum((d*d).sum(-1),1e-15),0,1)
    y=b+t[...,None]*d; return ((target-y)**2).sum(-1),t

def oracle(target,out,logits,m):
    cand=np.argsort(-logits,axis=1)[:,:m]; base=cand[:,:2]; opts=[(0,1)]+[(i,j) for i in range(2) for j in range(2,m)]
    idx=np.arange(len(target)); best=np.full(len(target),np.inf); chosen=base.copy(); alpha=np.zeros(len(target))
    for i,j in opts:
        a,b=cand[:,i],cand[:,j]; err,t=segment(target,out[idx,a],out[idx,b]); ok=err<best-1e-12
        best[ok]=err[ok]; chosen[ok]=np.stack([a,b],1)[ok]; alpha[ok]=t[ok]
    return best,chosen,alpha

def run(seed,corr):
    rng=np.random.default_rng(seed); n=1400; e=8; d=12; o=12; x=rng.normal(size=(n,d)); common=rng.normal(size=(d,o)); independent=rng.normal(size=(e,d,o)); w=(np.sqrt(corr)*common+np.sqrt(1-corr)*independent)/np.sqrt(d); r=rng.normal(size=(d,e))/np.sqrt(d); logits=x@r
    # symmetric four-level uniform grid, per expert; same codes in all arms
    scale=np.max(np.abs(w),axis=(1,2),keepdims=True)/3; levels=np.array([-3,-1,1,3]); q=levels[np.argmin(np.abs(w[...,None]/scale[...,None]-levels),axis=-1)]*scale
    out=np.einsum('nd,edo->neo',x,w); outq=np.einsum('nd,edo->neo',x,q); target,_,_=native(logits,out); base,idx,_=native(logits,outq)
    err0=((target-base)**2).sum(1); err1,_=segment(target,outq[np.arange(n),idx[:,0]],outq[np.arange(n),idx[:,1]])
    err2,route,t=oracle(target,outq,logits,4); assert np.all(err2<=err1+1e-9) and np.all(err1<=err0+1e-9)
    # offline oracle soft labels, simple ridge-logit surrogate, no test teacher at inference
    z=np.full((n,e),0.001); z[np.arange(n),route[:,0]]+=t; z[np.arange(n),route[:,1]]+=1-t; z/=z.sum(1,keepdims=True)
    tr=900; X=np.column_stack([x,np.ones(n)]); yy=np.log(z); yy-=yy.mean(1,keepdims=True); beta=np.linalg.solve(X[:tr].T@X[:tr]+10*np.eye(d+1),X[:tr].T@yy[:tr]); pred=X@beta
    # choose interpolation on development split only, then test
    dev=slice(tr,1100); test=slice(1100,None); scores=[]
    for a in [0,.1,.25,.5,1]:
        y,_,_=native((1-a)*logits+a*pred,outq); err=((target-y)**2).sum(1); scores.append((err[dev].mean(),a,err))
    _,a,err=min(scores,key=lambda q:q[0]); b=err0[test].mean()
    return dict(seed=seed,corr=corr,native=float(b),reweight_gain=float(1-err1[test].mean()/b),exchange_gain=float(1-err2[test].mean()/b),exchange_increment=float((err1[test].mean()-err2[test].mean())/b),student_gain=float(1-err[test].mean()/b),blend=a,swap_rate=float(np.mean(np.any(np.sort(route[test],axis=1)!=np.sort(idx[test],axis=1),axis=1))))

if __name__=='__main__':
    rows=[run(s,c) for c in [0,.5,.9] for s in range(20)]; summary={str(c):{k:float(np.mean([r[k] for r in rows if r['corr']==c])) for k in ['native','reweight_gain','exchange_gain','exchange_increment','student_gain','swap_rate']} for c in [0,.5,.9]}; result={'status':'synthetic CPU only','seeds_per_condition':20,'summary':summary,'rows':rows}; Path(__file__).with_name('toy_results.json').write_text(json.dumps(result,indent=2)); print(json.dumps(summary,indent=2))
