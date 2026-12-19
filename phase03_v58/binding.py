import numpy as np
import re, hashlib, json
from collections import Counter
def tokens(s):return re.findall(r"[a-z0-9]+",s.lower())
aliases={"resides":"lives","dwells":"lives","home":"lives","located":"lives","residence":"lives","occupation":"job","profession":"job","works":"job","employed":"job","birth":"born","birthday":"born","founded":"created","established":"created"}
def encode(s,semantic=False,d=128):
    v=np.zeros(d,np.float32)
    for t in tokens(s):
        if semantic:t=aliases.get(t,t)
        h=int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8).digest(),"little")
        v[h%d]+=1 if h>>63 else -1
    return v/max(np.linalg.norm(v),1e-8)

def key(name,rel,method):
    if method=="hash":return encode(name+" "+rel,True)
    def dense(s):
        seed=int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),"little")
        return np.random.default_rng(seed).choice([-1.,1.],128).astype(np.float32)/np.sqrt(128)
    if method=="pair":return dense(name+"|"+rel)
    return dense(name)*dense(rel)*np.sqrt(128)
def parse(q):
    ts=tokens(q)
    names=[t for t in ts if re.fullmatch(r"person[0-9]+",t)]
    rels={aliases.get(t,t) for t in ts}
    if "live" in rels:rels.add("lives")
    r=rels&{"lives","job"}
    if len(names)!=1 or len(r)!=1:return None
    return names[0],next(iter(r))
def run(seed,n):
    rng=np.random.default_rng(seed)
    names=[f"person{i}" for i in range(n)]
    vocab=[f"city{i}" for i in range(32)]+[f"job{i}" for i in range(32)]
    records=[];latest={};queries=[]
    def add(name,rel,val):
        records.append((name,rel,val));latest[name,rel]=val
    for name in names:
        add(name,"lives",int(rng.integers(32)));add(name,"job",int(rng.integers(32,64)))
    for name in names[:max(1,n//8)]:add(name,"lives",int(rng.integers(32)))
    for name in names:
        queries.extend([(name,"lives",f"Where does {name} live?","exact"),(name,"lives",f"What is the residence of {name}?","paraphrase"),(name,"job",f"What is the profession of {name}?","paraphrase")])
    for name in names[:max(1,n//8)]:queries.append((name,"lives",f"Where does {name} currently live?","update"))
    rows=[]
    for method in ["hash","pair","binding"]:
        for policy in ["fifo","update_priority"]:
            W=np.zeros((128,64),np.float32);K=np.zeros((32,128),np.float16);V=np.full(32,-1,np.int16)
            # Priority flags consume 32 bytes; compensate with 16 fewer fp16 coordinates in L1.
            if policy=="update_priority":K=np.zeros((32,127),np.float16)
            P=np.zeros(32,np.uint8) if policy=="update_priority" else np.empty(0,np.uint8)
            eye=np.eye(64,dtype=np.float32)
            for i,(name,rel,val) in enumerate(records):
                k=key(name,rel,method);W+=.5*np.outer(k,eye[val]-k@W)
                z=k[:K.shape[1]]
                sim=K.astype(np.float32)@z
                j=int(sim.argmax())
                if V[j]<0 or sim[j]<.98:
                    j=i%32 if policy=="fifo" else int(np.argmin(P)) if i>=32 else i
                    if policy=="update_priority" and i>=32 and i<2*n:j=i%32
                K[j]=z;V[j]=val
                if policy=="update_priority":P[j]=int(i>=2*n)
            size=W.nbytes+K.nbytes+V.nbytes+P.nbytes
            assert size<=41024
            for name,rel,q,kind in queries:
                parsed=parse(q);assert parsed is not None
                z=key(*parsed,method);scores=K.astype(np.float32)@z[:K.shape[1]];scores[V<0]=-2
                j=int(scores.argmax());m=int((z@W).argmax());h=int(V[j]) if scores[j]>.95 else m
                for model,pred in [("matrix",m),("hybrid",h)]:
                    rows.append(dict(seed=seed,n=n,kind=kind,method=method,policy=policy,model=model,correct=int(pred==latest[name,rel]),bytes=size if model=="hybrid" else W.nbytes))
    # Exact latest dictionary upper reference; payload bytes only, not Python object overhead.
    for name,rel,q,kind in queries:
        pred=latest.get(parse(q),-1)
        rows.append(dict(seed=seed,n=n,kind=kind,method="dictionary",policy="latest",model="exact",correct=int(pred==latest[name,rel]),bytes=sum(len(a.encode())+len(b.encode())+2 for a,b in latest)))
    return rows
rows=[r for seed in range(10) for n in [16,64,256,1024] for r in run(seed,n)]
with open("hamm-binding.json","w") as f:json.dump(rows,f)
for n in [16,64,256,1024]:
    for kind in ["exact","paraphrase","update"]:
        g=[r for r in rows if (r["n"],r["kind"])==(n,kind)]
        methods={}
        for m,p,b in sorted(set((r["method"],r["policy"],r["model"]) for r in g)):
            a=[r for r in g if (r["method"],r["policy"],r["model"])==(m,p,b)]
            means=[np.mean([r["correct"] for r in a if r["seed"]==s]) for s in range(10)]
            methods["/".join([m,p,b])]=dict(mean=float(np.mean(means)),std=float(np.std(means)),bytes=max(r["bytes"] for r in a))
        print(json.dumps(dict(n=n,kind=kind,methods=methods)))
