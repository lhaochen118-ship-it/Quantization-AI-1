"""Deterministic CPU illustration; not LLM evidence. Run: python toy_reference.py."""
import itertools, json
import numpy as np
rng=np.random.default_rng(17)
n=10000
m=rng.uniform(.1,1.5,n)
e=rng.normal(0,.8,n)
# Teacher endpoint margins (-m,+m); same individual squared error, opposite covariance.
results={}
for name, em, ep in [('common_mode',e,e),('opposite_mode',-e,e)]:
    delta=ep-em; a=(ep+em)/2
    assert np.allclose((ep**2+em**2)/2,a*a+delta*delta/4)
    assert np.allclose(np.maximum(abs(em),abs(ep)),abs(a)+abs(delta)/2)
    assert np.isclose(np.mean(delta**2),np.mean(ep**2)+np.mean(em**2)-2*np.mean(ep*em))
    both=(-m+em<0)&(m+ep>0)
    direction=(2*m+delta>0)
    assert np.all(both[abs(a)+abs(delta)/2<m])
    results[name]={'point_mse':float(np.mean((em**2+ep**2)/2)),'diff_mse':float(np.mean(delta**2)), 'pair_sign_retention':float(both.mean()),'contrast_direction_retention':float(direction.mean())}
# Exact discrete lattice search on a linear teacher, no tuning on test.
# Every seed uses the same 2-bit grid; pointwise vs fixed edge weighted objective.
Q=np.array(list(itertools.product([-.75,-.25,.25,.75],repeat=5)))
rows=[]
for seed in range(20):
    r=np.random.default_rng(seed); w=r.uniform(-.75,.75,5)
    def data(n):
        base=r.normal(size=(n,5))*np.array([2,2,2,.25,.25]); edit=r.normal(size=(n,5))*np.array([.1,.1,.1,1,1]); return base-edit,base+edit
    x0,x1=data(256); t0,t1=data(1024)
    def metrics(x0,x1):
        e0=x0@(Q-w).T; e1=x1@(Q-w).T
        return np.mean((e0**2+e1**2)/2,axis=0),np.mean((e1-e0)**2,axis=0)
    p,d=metrics(x0,x1); pt,dt=metrics(t0,t1)
    i,j=np.argmin(p),np.argmin(p+.5*d)
    rows.append({'seed':seed,'point_baseline':float(pt[i]),'point_cdq':float(pt[j]),'diff_baseline':float(dt[i]),'diff_cdq':float(dt[j]),'different_codes':bool(i!=j)})
results['lattice']={'seeds':20,'candidate_codes':len(Q),'mean':{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='seed'},'per_seed':rows}
print(json.dumps(results,indent=2))
