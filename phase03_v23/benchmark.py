import argparse, random, math, json, time, zlib, struct
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--kind',required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--task',required=True)
a=p.parse_args()
rng=random.Random(a.seed)
# Explicit synthetic generative schema; no claim of learned semantics.
def pack(xs): return struct.pack('<'+'H'*len(xs),*xs)
def run(n,noise):
    concepts=[rng.randrange(512) for _ in range(64)]
    ids=[rng.randrange(64) for _ in range(n)]
    vals=[(concepts[k]+(rng.randrange(1,512) if rng.random()<noise else 0))%512 for k in ids]
    if a.task=='random': vals=[rng.randrange(512) for _ in ids]
    raw=pack([x for pair in zip(ids,vals) for x in pair])
    t=time.perf_counter()
    kind=a.kind
    if kind=='raw': blob=raw; pred=vals
    elif kind=='zlib':
        blob=zlib.compress(raw,9); pred=list(struct.unpack('<'+'H'*(2*n),zlib.decompress(blob)))[1::2]
    else:
        # Learn prototypes from first half only; encode remaining records.
        from collections import Counter
        counts=[Counter() for _ in range(64)]
        for k,v in zip(ids[:n//2],vals[:n//2]): counts[k][v]+=1
        proto=[c.most_common(1)[0][0] if c else 0 for c in counts]
        ids=ids[n//2:]; vals=vals[n//2:]; raw=pack([x for pair in zip(ids,vals) for x in pair])
        base=bytes(ids); pred=[proto[k] for k in ids]
        exceptions=[(i,v) for i,v in enumerate(vals) if v!=pred[i]]
        if kind=='prototype': exceptions=[]
        elif kind=='budget': exceptions=exceptions[:len(ids)//100]
        elif kind=='residual': pass
        else: raise ValueError(kind)
        blob=pack(proto)+base+b''.join(struct.pack('<IH',i,v) for i,v in exceptions)
        if kind=='residual': blob=zlib.compress(blob,9)
        decoded=zlib.decompress(blob) if kind=='residual' else blob
        table=struct.unpack('<64H',decoded[:128]); keys=decoded[128:128+len(ids)]
        pred=[table[k] for k in keys]
        for i,v in struct.iter_unpack('<IH',decoded[128+len(ids):]): pred[i]=v
    return dict(kind=kind,seed=a.seed,task=a.task,n=n,noise=noise,raw_bytes=len(raw),stored_bytes=len(blob),ratio=len(raw)/len(blob),exact=sum(x==y for x,y in zip(vals,pred))/len(vals),seconds=time.perf_counter()-t)
rows=[run(n,e) for n in [8192,65536,250000] for e in [0,.01,.1,.5]]
Path('results').mkdir(exist_ok=True)
Path('results/result.json').write_text(json.dumps(rows))
for row in rows: print('HMC',json.dumps(row),flush=True)
