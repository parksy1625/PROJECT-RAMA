import json,time
import numpy as np
from hamm import HAMM

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

rows=[]
for seed in range(10):
    rng=np.random.default_rng(seed)
    for n in [16,32,64,128,256,1024]:
        for correlation in [0.,.5,.9]:
            m=HAMM()
            # Same byte budget, direct-address baseline (known bounded key universe).
            direct=np.full(m.state_bytes//8,-1,dtype=np.int64)
            baseline=np.zeros((38,38),dtype=np.float32) # 5776 bytes
            keys=unit(rng.normal(size=(n,38))+correlation*5*rng.normal(size=(1,38))).astype(np.float32)
            values=rng.integers(0,32,n)
            targets=np.eye(32,dtype=np.float32)
            importance=rng.random(n)
            t=time.perf_counter()
            for i in range(n):
                m.exact_write(i,int(values[i]),float(importance[i]))
                m.semantic_write(keys[i,:32],targets[values[i]])
                k=keys[i]
                v=np.pad(targets[values[i]],(0,6))
                baseline+=np.outer(k,v-k@baseline)
                if i<len(direct): direct[i]=values[i]
            elapsed=time.perf_counter()-t
            top=np.argsort(importance)[-min(n,32):]
            for noise in [0.,.1,.3]:
                query=unit(keys+noise*rng.normal(size=keys.shape)).astype(np.float32)
                sem=np.array([m.semantic_read(k[:32]).argmax() for k in query])
                base=(query@baseline)[:,:32].argmax(1)
                rows.append(dict(seed=seed,n=n,correlation=correlation,noise=noise,
                    exact=float(np.mean([m.exact_read(i)==values[i] for i in range(n)])),
                    important_exact=float(np.mean([m.exact_read(int(i))==values[i] for i in top])),
                    semantic=float(np.mean(sem==values)),matrix_baseline=float(np.mean(base==values)),
                    direct=float(np.mean([i<len(direct) and direct[i]==values[i] for i in range(n)])),
                    state_bytes=m.state_bytes,write_seconds=elapsed))
            assert m.state_bytes==5824
            i=int(top[-1]);assert m.exact_write(i,999,1.) and m.exact_read(i)==999
    for length in [1024,4096,16384,65536,262144,1048576]:
        m=HAMM();m.exact_write(0,123,2.)
        t=time.perf_counter()
        for i in range(1,length): m.exact_write(i,i,.1)
        assert m.exact_read(0)==123 and m.state_bytes==5824
        rows.append(dict(seed=seed,length=length,protected_recall=1,state_bytes=m.state_bytes,seconds=time.perf_counter()-t))
    # Non-identical clustered inputs, measure retrieval purity and centroid coverage.
    m=HAMM();centers=unit(rng.normal(size=(8,32))).astype(np.float32)
    labels=np.repeat(np.arange(8),100);rng.shuffle(labels)
    for label in labels: m.consolidate(centers[label]+.03*rng.normal(size=32))
    held=unit(centers[labels]+.03*rng.normal(size=(len(labels),32)))
    mapping=(m.centroids@centers.T).argmax(1)
    pred=mapping[(held@m.centroids.T).argmax(1)]
    rows.append(dict(seed=seed,cluster_accuracy=float(np.mean(pred==labels)),coverage=int(len(set(mapping.tolist()))),count_retained=int(m.counts.sum()),state_bytes=m.state_bytes))
with open("hamm-stress.json","w") as f:json.dump(rows,f,indent=2)
for n in [16,32,64,128,256,1024]:
    for c in [0.,.5,.9]:
        for noise in [0.,.1,.3]:
            group=[r for r in rows if r.get("n")==n and r.get("correlation")==c and r.get("noise")==noise]
            assert len(group)==10
            print(json.dumps(dict(n=n,correlation=c,noise=noise,metrics={k:dict(mean=float(np.mean([r[k] for r in group])),std=float(np.std([r[k] for r in group]))) for k in ["exact","important_exact","semantic","matrix_baseline","direct"]})))
for r in rows:
    if "n" not in r:print(json.dumps(r))
