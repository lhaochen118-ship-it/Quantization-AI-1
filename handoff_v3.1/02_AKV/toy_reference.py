"""Synthetic fixed-grid anchor study; no actual causal traces. No pretrained LLM claims."""
import numpy as np, json
from pathlib import Path

def att(q,k,v):
    z=q@k.T/np.sqrt(k.shape[1]); z-=z.max(axis=1,keepdims=True); p=np.exp(z); p/=p.sum(axis=1,keepdims=True); return p,p@v

def grid(x,b,axis):
    # same grid for all methods; no clipping beyond original min/max
    lo=x.min(axis=axis,keepdims=True); hi=x.max(axis=axis,keepdims=True); s=np.maximum(hi-lo,1e-12)/(2**b-1)
    t=np.clip((x-lo)/s,0,2**b-1); a=np.floor(t)*s+lo; c=np.ceil(t)*s+lo
    return a,c,np.where(np.abs(x-a)<=np.abs(x-c),a,c)

def fit_v(p,target,a,c,v,seed,sweeps=3):
    v=v.copy(); r=p@v-target; rng=np.random.default_rng(seed)
    for _ in range(sweeps):
        for idx in rng.permutation(v.size):
            i,j=np.unravel_index(idx,v.shape); new=c[i,j] if v[i,j]==a[i,j] else a[i,j]; delta=new-v[i,j]
            if 2*delta*(p[:,i]@r[:,j])+delta**2*(p[:,i]@p[:,i]) < -1e-13:
                v[i,j]=new; r[:,j]+=delta*p[:,i]
    return v

def metric(q,k,v,kq,vq):
    _,y=att(q,k,v); _,yk=att(q,kq,v); _,yq=att(q,kq,vq)
    ek=yk-y; ev=yq-yk; cross=2*np.mean(ek*ev)
    mse=np.mean((yq-y)**2); assert np.isclose(mse,np.mean(ek**2)+np.mean(ev**2)+cross)
    return dict(mse=float(mse),cross=float(cross),ek=float(np.mean(ek**2)),ev=float(np.mean(ev**2)),vmse=float(np.mean((vq-v)**2)))

def run():
    results=[]
    for seed in range(30):
        rng=np.random.default_rng(seed); n,d=32,8
        # Keys and values correlated; also independent values, and shifted query regime
        k=rng.normal(size=(n,d)); mix=rng.normal(size=(d,d))/np.sqrt(d)
        for reg in ['correlated','independent']:
            v=(k@mix+.4*rng.normal(size=(n,d))) if reg=='correlated' else rng.normal(size=(n,d))
            q=rng.normal(size=(64,d)); hold=rng.normal(size=(256,d)); shifted=rng.normal(size=(256,d))*2+1
            for b in [2,3,4]:
                _,_,kq=grid(k,b,0); a,c,v0=grid(v,b,1)
                p,y=att(q,k,v); pq,yk=att(q,kq,v)
                methods={'rtn':v0,'separate':fit_v(pq,yk,a,c,v0,seed),'coupled':fit_v(pq,y,a,c,v0,seed), 'original_key_fit':fit_v(p,y,a,c,v0,seed)}
                for split,qs in [('anchor',q),('heldout',hold),('shifted',shifted)]:
                    for method,vq in methods.items():
                        results.append(dict(seed=seed,regime=reg,bits=b,split=split,method=method,**metric(qs,k,v,kq,vq)))
    summary=[]
    for reg in ['correlated','independent']:
      for b in [2,3,4]:
       for split in ['anchor','heldout','shifted']:
        base=[r for r in results if (r['regime'],r['bits'],r['split'],r['method'])==(reg,b,split,'rtn')]; base=np.array([r['mse'] for r in base]);
        for m in ['rtn','separate','coupled','original_key_fit']:
          rr=[r for r in results if (r['regime'],r['bits'],r['split'],r['method'])==(reg,b,split,m)]; arr=np.array([r['mse'] for r in rr]);
          summary.append(dict(regime=reg,bits=b,split=split,method=m,mean_mse=float(arr.mean()),mean_relative_mse=float(np.mean(arr/base)),wins_vs_rtn=int((arr<base).sum()),mean_cross=float(np.mean([r['cross'] for r in rr]))))
    out={'protocol':'30 seeds; 32 tokens, d=8; 64 synthetic anchors; 256 iid heldout and 256 shifted queries; K per-channel, V per-token affine grids; identical bit grids; coordinate sweeps=3. Not actual causal LLM traces.', 'summary':summary,'raw':results}
    Path(__file__).with_name('toy_results.json').write_text(json.dumps(out,indent=2));
    for x in summary:
      if x['split']!='anchor' and x['method']=='coupled': print(x)
if __name__=='__main__':run()
