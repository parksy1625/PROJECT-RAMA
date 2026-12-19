import json,time
import numpy as np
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
            for method in ["adaptive_v581","partial_center","adaptive_center","adaptive_center_slow","residual_replay"]:
                m=HAMM()
                m.centroids=m.centroids[:7].copy()
                m.counts=m.counts[:7].copy()
                mean=np.zeros(32,dtype=np.float32)
                size=m.state_bytes+mean.nbytes
                assert size<=5824
                def alpha():
                    if method=="partial_center":return .8
                    if method.startswith("adaptive_center"):return float(np.clip(np.linalg.norm(mean)*1.5,0,1))
                    return 1.
                t=time.perf_counter()
                for i,(raw,label) in enumerate(zip(keys,values)):
                    k=unit(raw[:32])
                    z=k-alpha()*mean
                    mean+=(k-mean)/(i+1)
                    novelty=float(np.linalg.norm(z))
                    rate=min(1.,max(.1,novelty))
                    if method=="adaptive_center_slow":rate*=.5
                    m.exact_write(i,int(label),float(importance[i]))
                    m.semantic_write(unit(z),targets[label],rate)
                    if method=="residual_replay":
                        # Rehearse only current input with a deterministic perturbation; no extra persistent buffer.
                        perturb=np.roll(k,1)*.05
                        m.semantic_write(unit(unit(k+perturb)-mean),targets[label],rate*.5)
                sec=time.perf_counter()-t
                for noise,q in zip([0.,.1,.3],queries):
                    z=unit(unit(q[:,:32])-alpha()*mean)
                    pred=(z@m.matrix).argmax(1)
                    exact=[m.exact_read(i) for i in range(n)]
                    joint=np.array([p if e is None else e for p,e in zip(pred,exact)])
                    top=np.argsort(importance)[-min(n,32):]
                    rows.append(dict(seed=seed,n=n,c=c,noise=noise,method=method,semantic=float(np.mean(pred==values)),joint=float(np.mean(joint==values)),important=float(np.mean([exact[i]==values[i] for i in top])),bytes=size,seconds=sec))
                # Separate L3 capacity test on seven clusters, plus overflow test on eight.
                for clusters in [7,8]:
                    crng=np.random.default_rng(seed+10000+clusters)
                    centers=unit(crng.normal(size=(clusters,32))).astype(np.float32)
                    labels=np.repeat(np.arange(clusters),100);crng.shuffle(labels)
                    for label in labels:m.consolidate(centers[label]+.03*crng.normal(size=32))
                    held=unit(centers[labels]+.03*crng.normal(size=(len(labels),32)))
                    mapping=(m.centroids@centers.T).argmax(1)
                    pred=mapping[(held@m.centroids.T).argmax(1)]
                    if n==16 and c==0:rows.append(dict(seed=seed,method=method,clusters=clusters,cluster_accuracy=float(np.mean(pred==labels)),coverage=len(set(mapping.tolist()))))
                    m.centroids.fill(0);m.counts.fill(0)
with open("hamm-residual.json","w") as f:json.dump(rows,f,indent=2)
for n in [16,32,64,128,256,1024]:
    for c in [0.,.5,.9]:
        for noise in [0.,.1,.3]:
            group=[r for r in rows if r.get("n")==n and r.get("c")==c and r.get("noise")==noise]
            assert len(group)==50
            print(json.dumps(dict(n=n,c=c,noise=noise,methods={method:{metric:dict(mean=float(np.mean([r[metric] for r in group if r["method"]==method])),std=float(np.std([r[metric] for r in group if r["method"]==method]))) for metric in ["semantic","joint","important","bytes","seconds"]} for method in ["adaptive_v581","partial_center","adaptive_center","adaptive_center_slow","residual_replay"]})))
for r in rows:
    if "clusters" in r:print(json.dumps(r))
