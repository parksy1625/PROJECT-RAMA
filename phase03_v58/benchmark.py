import json
import numpy as np
from hamm import HAMM

rows=[]
for seed in range(5):
    rng=np.random.default_rng(seed)
    m=HAMM()
    initial=m.state_bytes
    keys=rng.choice(10000,32,replace=False)
    vals=rng.integers(0,10000,32)
    for k,v in zip(keys,vals): m.exact_write(k,v)
    exact=sum(m.exact_read(k)==v for k,v in zip(keys,vals))/32
    q,_=np.linalg.qr(rng.normal(size=(32,32)))
    q=q.astype(np.float32)
    targets=q[::-1].copy()
    for k,v in zip(q,targets): m.semantic_write(k,v)
    semantic=np.mean([np.argmax(targets@m.semantic_read(k))==i for i,k in enumerate(q)])
    for _ in range(100):
        for k in q[:8]: m.consolidate(k)
    assert m.state_bytes==initial
    assert exact==1 and semantic==1
    assert sorted(m.counts.tolist())==[100]*8
    m.exact_write(keys[0],12345)
    assert m.exact_read(keys[0])==12345
    rows.append(dict(seed=seed,exact=float(exact),orthogonal_recall=float(semantic),state_bytes=initial,duplicate_inputs=800,centroids=8))
print(json.dumps(rows,indent=2))
with open("hamm-smoke.json","w") as f: json.dump(rows,f,indent=2)
