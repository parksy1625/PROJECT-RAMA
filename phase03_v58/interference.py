import numpy as np
import json,time
from hamm import HAMM

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

rows=[]
for seed in range(10):
    rng=np.random.default_rng(seed)
    for n in [16,32,64,128,256,1024]:
        for c in [0.,.5,.9]:
            keys=unit(rng.normal(size=(n,38))+c*5*rng.normal(size=(1,38))).astype(np.float32)
            values=rng.integers(0,32,n)
            importance=rng.random(n)
            targets=np.eye(32,dtype=np.float32)
            queries=[unit(keys+noise*rng.normal(size=keys.shape)).astype(np.float32) for noise in [0.,.1,.3]]
            for method in ["delta","centered","centered_adaptive","centered_router"]:
                m=HAMM()
                # Reallocate 128 bytes from L3 (one centroid plus count);
                # use 7 centroids and a 32-float running mean.
                if method!="delta":
                    m.centroids=m.centroids[:7].copy()
                    m.counts=m.counts[:7].copy()
                    mean=np.zeros(32,dtype=np.float32)
                else:mean=None
                size=m.state_bytes+(0 if mean is None else mean.nbytes)
                assert size<=5824
                t=time.perf_counter()
                for i,(raw,label) in enumerate(zip(keys,values)):
                    k=unit(raw[:32])
                    m.exact_write(i,int(label),float(importance[i]))
                    if mean is not None:
                        z=k-mean if i else k
                        mean+=(k-mean)/(i+1)
                        novelty=float(np.linalg.norm(z))
                        k=unit(z)
                    else:novelty=1.
                    rate=1. if method in ["delta","centered"] else min(1.,max(.1,novelty))
                    # Rule-based routing ablation, not learned routing.
                    if method=="centered_router" and novelty<.15:
                        continue
                    m.semantic_write(k,targets[label],rate)
                sec=time.perf_counter()-t
                for noise,q in zip([0.,.1,.3],queries):
                    z=unit(q[:,:32]) if mean is None else unit(unit(q[:,:32])-mean)
                    pred=(z@m.matrix).argmax(1)
                    exact=[m.exact_read(i) for i in range(n)]
                    joint=np.array([p if e is None else e for p,e in zip(pred,exact)])
                    rows.append(dict(seed=seed,n=n,c=c,noise=noise,method=method,semantic=float(np.mean(pred==values)),joint=float(np.mean(joint==values)),bytes=size,seconds=sec))
with open("hamm-interference.json","w") as f:json.dump(rows,f,indent=2)
for n in [16,32,64,128,256,1024]:
    for c in [0.,.5,.9]:
        for noise in [0.,.1,.3]:
            group=[r for r in rows if r["n"]==n and r["c"]==c and r["noise"]==noise]
            assert len(group)==40
            print(json.dumps(dict(n=n,c=c,noise=noise,methods={method:{metric:dict(mean=float(np.mean([r[metric] for r in group if r["method"]==method])),std=float(np.std([r[metric] for r in group if r["method"]==method]))) for metric in ["semantic","joint","bytes","seconds"]} for method in ["delta","centered","centered_adaptive","centered_router"]})))
