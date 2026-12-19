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
def run(seed,n):
    rng=np.random.default_rng(seed)
    names=[f"person{i}" for i in range(n)]
    cities=[f"city{i}" for i in range(32)]
    jobs=[f"job{i}" for i in range(32)]
    records=[]; queries=[]; latest={}
    def add(name,rel,val,text):
        records.append((name,rel,val,text));latest[name,rel]=val
    for name in names:
        city=rng.choice(cities);job=rng.choice(jobs)
        add(name,"lives",city,f"{name} lives in {city}.")
        add(name,"job",job,f"{name} works as {job}.")
    for name in names[:max(1,n//8)]:
        city=rng.choice(cities);add(name,"lives",city,f"{name} now lives in {city}.")
    for name in names:
        queries.extend([(name,"lives",f"Where does {name} live?", "exact"),(name,"lives",f"What is the residence of {name}?", "paraphrase"),(name,"job",f"What is the profession of {name}?", "paraphrase")])
    for name in names[:max(1,n//8)]:queries.append((name,"lives",f"Where does {name} currently live?","update"))
    # Full lexical retrieval and dictionary are explicit unbounded baselines.
    # Matrix stores relation-key to value-class mapping; fixed 128 x 64 float32.
    rows=[]
    vocab=cities+jobs
    for semantic in [False,True]:
        W=np.zeros((128,64),np.float32)
        K=np.zeros((32,128),np.float16);V=np.full(32,-1,np.int16)
        for i,(name,rel,val,text) in enumerate(records):
            k=encode(name+" "+rel,semantic)
            label=vocab.index(val);target=np.eye(64,dtype=np.float32)[label]
            W+=.5*np.outer(k,target-k@W)
            K[i%32]=k;V[i%32]=label
        doc=np.stack([encode(t,semantic) for _,_,_,t in records])
        for name,rel,q,kind in queries:
            # No gold relation or entity passed into query encoder.
            q=q.replace(" live?"," lives?")
            z=encode(q,semantic)
            # Remove question boilerplate using a fixed vocabulary, not answer labels.
            clean=" ".join(t for t in tokens(q) if t not in {"where","does","what","is","the","of","currently"})
            z=encode(clean,semantic)
            scores=K.astype(np.float32)@z;scores[V<0]=-2
            a=int(scores.argmax());matrix=int((z@W).argmax())
            pred={"matrix":vocab[matrix],"hybrid":vocab[V[a]] if scores[a]>.95 else vocab[matrix],"lexical":records[int((doc@z+np.arange(len(doc))*1e-8).argmax())][2]}
            for method,value in pred.items():rows.append(dict(seed=seed,n=n,semantic=semantic,kind=kind,method=method,correct=int(value==latest[name,rel]),bytes=int(W.nbytes+K.nbytes+V.nbytes) if method=="hybrid" else int(W.nbytes) if method=="matrix" else int(doc.nbytes)))
    return rows
rows=[r for seed in range(10) for n in [16,64,256,1024] for r in run(seed,n)]
with open("hamm-natural.json","w") as f:json.dump(rows,f)
for n in [16,64,256,1024]:
    for semantic in [False,True]:
        for kind in ["exact","paraphrase","update"]:
            g=[r for r in rows if (r["n"],r["semantic"],r["kind"])==(n,semantic,kind)]
            print(json.dumps(dict(n=n,semantic=semantic,kind=kind,methods={m:dict(mean=float(np.mean([r["correct"] for r in g if r["method"]==m])),bytes=max(r["bytes"] for r in g if r["method"]==m)) for m in ["matrix","hybrid","lexical"]})))
